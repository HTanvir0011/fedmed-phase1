"""Frozen SAM ViT-B with LoRA on attention Q/V and/or both MLP linears of every image-encoder block (FedMed-LoRA)."""
import fnmatch
import math
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SamModel

from .data import SAM_SIZE

# variant -> (adapt attention Q/V, adapt MLP lin1 + lin2); 'full' (no LoRA, all encoder + decoder weights) is in build_model
VARIANTS = {'none': (False, False), 'attn': (True, False), 'mlp': (False, True), 'dual': (True, True)}


class LoRA(nn.Module):
    """Delta W x = s * A @ B @ x in the paper's notation: B (r x d_in) projects down, A (d_out x r) projects up.
    A starts at zero, so the adapted model equals pretrained SAM at step 0. (PEFT names these the other way round.)"""

    def __init__(self, d_in, d_out, rank, alpha):
        super().__init__()
        self.B = nn.Parameter(torch.empty(rank, d_in))
        self.A = nn.Parameter(torch.zeros(d_out, rank))
        nn.init.kaiming_uniform_(self.B, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return F.linear(F.linear(x, self.B), self.A) * self.scale


class LoRALinear(nn.Module):
    """W x + s A B x around a frozen nn.Linear (used for MLP lin1 and lin2)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.lora = LoRA(base.in_features, base.out_features, rank, alpha)

    def forward(self, x):
        return self.base(x) + self.lora(x)


class LoRAQV(nn.Module):
    """SAM fuses Q, K and V in one Linear whose output is [Q | K | V]; Q and V get LoRA, K stays frozen."""

    def __init__(self, qkv, rank, alpha):
        super().__init__()
        d = qkv.in_features
        assert qkv.out_features == 3 * d, qkv
        self.qkv = qkv
        self.lora_q = LoRA(d, d, rank, alpha)
        self.lora_v = LoRA(d, d, rank, alpha)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return torch.cat([q + self.lora_q(x), k, v + self.lora_v(x)], dim=-1)


def inject_lora(sam, variant, rank, alpha):
    """Freeze all of SAM, then wrap the selected projections. Returns the adapted module names for logging."""
    attn, mlp = VARIANTS[variant]
    sam.requires_grad_(False)
    hits = []
    for i, layer in enumerate(sam.vision_encoder.layers):
        if attn:
            layer.attn.qkv = LoRAQV(layer.attn.qkv, rank, alpha)
            hits.append(f'vision_encoder.layers.{i}.attn.qkv[Q,V]')
        if mlp:
            layer.mlp.lin1 = LoRALinear(layer.mlp.lin1, rank, alpha)
            layer.mlp.lin2 = LoRALinear(layer.mlp.lin2, rank, alpha)
            hits += [f'vision_encoder.layers.{i}.mlp.lin1', f'vision_encoder.layers.{i}.mlp.lin2']
    return hits


def inject_decoder_lora(sam, rank, alpha):
    """LoRA on the Q and V projections of every attention in the mask decoder's two-way transformer (7 attentions in
    SAM: self, token-to-image and image-to-token in both layers, plus the final token-to-image), so that the otherwise
    frozen decoder can learn to read class tokens."""
    hits = []
    for name, m in sam.mask_decoder.transformer.named_modules():
        if hasattr(m, 'q_proj') and hasattr(m, 'v_proj') and isinstance(m.q_proj, nn.Linear):
            m.q_proj, m.v_proj = LoRALinear(m.q_proj, rank, alpha), LoRALinear(m.v_proj, rank, alpha)
            hits.append(f'mask_decoder.transformer.{name}[Q,V]')
    return hits


def build_model(mcfg, sam=None):
    """SAM from a local folder or Hugging Face id, with LoRA injected. Pass `sam` to wrap an already-built model (tests).
    model.class_tokens = N adds one learnable prompt token per class id 1..N (row 0 unused), appended to each box's
    prompt tokens so the decoder knows which structure a prompt asks for; model.decoder_lora_rank adds decoder LoRA."""
    if sam is None:
        sam = SamModel.from_pretrained(mcfg['checkpoint'], revision=mcfg.get('revision'), attn_implementation='sdpa')
    if mcfg['lora'] == 'full':  # reference: full fine-tuning of image encoder + mask decoder, prompt encoder frozen (as MedSAM)
        sam.requires_grad_(False)
        sam.vision_encoder.requires_grad_(True)
        sam.mask_decoder.requires_grad_(True)
        hits = ['vision_encoder (all parameters)', 'mask_decoder (all parameters)']
    else:
        hits = inject_lora(sam, mcfg['lora'], mcfg['rank'], mcfg['alpha'])
    if mcfg.get('train_decoder'):
        sam.mask_decoder.requires_grad_(True)
    if mcfg.get('decoder_lora_rank'):
        hits += inject_decoder_lora(sam, mcfg['decoder_lora_rank'], mcfg.get('decoder_lora_alpha', mcfg['decoder_lora_rank']))
    if mcfg.get('class_tokens'):
        width = sam.config.mask_decoder_config.hidden_size
        sam.class_tokens = nn.Parameter(torch.randn(mcfg['class_tokens'] + 1, width) * 0.02)
        hits.append(f'class_tokens ({mcfg["class_tokens"]} x {width})')
    assert mcfg.get('presence') or not (mcfg.get('locate') or mcfg.get('presence_queries')), \
        'model.locate and model.presence_queries need model.presence'
    if mcfg.get('presence'):  # one logit per class and slice: is the structure on it at all (see presence)
        assert mcfg.get('class_tokens'), 'model.presence needs model.class_tokens'
        sam.presence_head = PresenceHead(sam.config.mask_decoder_config.hidden_size, locate=bool(mcfg.get('locate')),
                                         classes=mcfg['class_tokens'] if mcfg.get('presence_queries') else 0)
        hits.append('presence head (class-token cross-attention)' + (' with coarse masks' if mcfg.get('locate') else '')
                    + (' and its own class queries' if mcfg.get('presence_queries') else ''))
    sam.presence = bool(mcfg.get('presence'))
    if mcfg.get('freeze'):  # e.g. FFA-LoRA: the input-side factor B stays at a random value shared by every site
        for n, prm in sam.named_parameters():
            if prm.requires_grad and any(fnmatch.fnmatchcase(n, pat) for pat in mcfg['freeze']):
                g = torch.Generator().manual_seed(mcfg.get('freeze_seed', 0) * 1_000_003 + zlib.crc32(n.encode()))
                with torch.no_grad():  # U(-1/sqrt(fan_in), 1/sqrt(fan_in)), as LoRA's B; rebuilt identically at evaluation
                    prm.copy_((torch.rand(prm.shape, generator=g) * 2 - 1) / math.sqrt(prm.shape[-1]))
                prm.requires_grad_(False)
        hits.append(f'frozen: {mcfg["freeze"]}')
    if mcfg.get('grad_checkpointing'):
        sam.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return sam, hits


def embed(sam, image):
    """(B, 3, 1024, 1024) -> (B, 256, 64, 64). Not SamModel.get_image_embeddings, which runs under no_grad."""
    return sam.vision_encoder(image).last_hidden_state


class PresenceHead(nn.Module):
    """Whether each class is on a slice: every class token attends over the image embedding (one cross-attention
    layer, keys with SAM's positional encoding), then an MLP reads out one logit per class (a DETR/MaskFormer-style
    query head). Supervised on every class a site annotates, so absence is learned from all of them at once.
    locate (model.locate): each class also reads out a mask embedding whose dot product with per-pixel features is a
    coarse mask on the embedding's 64 x 64 grid (MaskFormer-style), where automatic mode puts its box prompt.
    classes (model.presence_queries): the head's own learnable per-class offsets, added to the detached class tokens, so
    the queries adapt to detection without touching the tokens the decoder segments with. Rows as class_tokens (row 0,
    background, unused), so federated label-aware averaging treats them like the tokens."""

    def __init__(self, dim, heads=8, locate=False, classes=0):
        super().__init__()
        if classes:
            self.query = nn.Parameter(torch.zeros(classes + 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        if locate:
            self.mask = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.pix = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, dim, 1))

    def forward(self, tokens, emb, pos):  # (C, D), (1, D, H, W), (1, D, H, W) -> (C,), (C, H, W) or None
        if hasattr(self, 'query'):
            tokens = tokens + self.query[1:]
        a, _ = self.attn(tokens[None], (emb + pos).flatten(2).transpose(1, 2), emb.flatten(2).transpose(1, 2))
        q = self.norm(tokens[None] + a)[0]
        coarse = None
        if hasattr(self, 'mask'):
            coarse = (self.mask(q) @ self.pix(emb)[0].flatten(1) / q.shape[1] ** 0.5).view(len(q), *emb.shape[-2:])
        return self.out(q)[:, 0], coarse


def presence(sam, emb, coarse=False):
    """model.presence: presence logits of classes 1..N (index k is class k + 1) on the slice behind `emb` (1, D, H, W);
    coarse=True: (logits, coarse mask logits (N, 64, 64), None without model.locate). The class tokens enter detached:
    trained through them, presence halved how well a token alone localises its class (15 Nov pilots); detached alone,
    federated presence AUC fell from 0.94 to 0.88 (pilots5), hence the head's own queries (model.presence_queries)."""
    logits, masks = sam.presence_head(sam.class_tokens[1:].detach(), emb, sam.get_image_wide_positional_embeddings())
    return (logits, masks) if coarse else logits


def decode(sam, emb, boxes, classes=None):
    """Image embedding (1, 256, 64, 64) + K boxes (K, 4) in the 1024 frame -> K low-res mask logits (K, 256, 256).
    With class tokens (model.class_tokens) and `classes` (K class ids), each prompt also carries its class token; a box
    row of NaN means "no box" (its two corner tokens become SAM's not-a-point token), so prompts with and without a
    box share one call. Without class tokens, `classes` is ignored and SAM runs exactly as before."""
    tokens = getattr(sam, 'class_tokens', None)
    if tokens is None or classes is None:
        return sam(image_embeddings=emb, input_boxes=boxes[None], multimask_output=False).pred_masks[0, :, 0]
    pe = sam.prompt_encoder
    missing = torch.isnan(boxes).any(1)
    corners = pe._embed_boxes(torch.nan_to_num(boxes)[None])  # (1, K, 2, D)
    corners = torch.where(missing[None, :, None, None], pe.not_a_point_embed.weight.to(corners.dtype), corners)
    sparse = torch.cat([corners, tokens[classes][None, :, None, :].to(corners.dtype)], dim=2)
    dense = pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, *emb.shape[-2:])
    pos = sam.get_image_wide_positional_embeddings().repeat(emb.shape[0], 1, 1, 1)
    masks, _ = sam.mask_decoder(image_embeddings=emb, image_positional_embeddings=pos, sparse_prompt_embeddings=sparse,
                                dense_prompt_embeddings=dense, multimask_output=False)
    return masks[0, :, 0]


def to_original(logits, hw, orig):
    """SAM post-processing: 256 -> 1024 canvas, crop the resized slice region, resize to original pixels (bilinear)."""
    x = F.interpolate(logits[:, None].float(), (SAM_SIZE, SAM_SIZE), mode='bilinear', align_corners=False)
    return F.interpolate(x[..., :hw[0], :hw[1]], tuple(orig), mode='bilinear', align_corners=False)[:, 0]


@torch.no_grad()
def predict(sam, image, boxes, hw, orig, chunk=16, classes=None):
    """Per-box logits at original resolution (K, H, W); the encoder runs once, the decoder in chunks of boxes."""
    emb = embed(sam, image[None])
    cls = classes.split(chunk) if classes is not None else [None] * len(boxes.split(chunk))
    return torch.cat([to_original(decode(sam, emb, b, c), hw, orig) for b, c in zip(boxes.split(chunk), cls)])


def trainable_state(sam):
    return {n: p.detach().clone() for n, p in sam.named_parameters() if p.requires_grad}


def load_trainable(sam, state):
    params = dict(sam.named_parameters())
    assert set(state) == {n for n, p in params.items() if p.requires_grad}, 'trainable tensors do not match'
    for n, v in state.items():
        params[n].data.copy_(v)


def param_counts(sam):
    ps = list(sam.parameters())
    return sum(p.numel() for p in ps), sum(p.numel() for p in ps if p.requires_grad)
