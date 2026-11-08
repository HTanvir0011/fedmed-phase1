"""Frozen SAM ViT-B with LoRA on attention Q/V and/or both MLP linears of every image-encoder block (FedMed-LoRA)."""
import math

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


def build_model(mcfg, sam=None):
    """SAM from a local folder or Hugging Face id, with LoRA injected. Pass `sam` to wrap an already-built model (tests)."""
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
    if mcfg.get('grad_checkpointing'):
        sam.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return sam, hits


def embed(sam, image):
    """(B, 3, 1024, 1024) -> (B, 256, 64, 64). Not SamModel.get_image_embeddings, which runs under no_grad."""
    return sam.vision_encoder(image).last_hidden_state


def decode(sam, emb, boxes):
    """Image embedding (1, 256, 64, 64) + K boxes (K, 4) in the 1024 frame -> K low-res mask logits (K, 256, 256)."""
    return sam(image_embeddings=emb, input_boxes=boxes[None], multimask_output=False).pred_masks[0, :, 0]


def to_original(logits, hw, orig):
    """SAM post-processing: 256 -> 1024 canvas, crop the resized slice region, resize to original pixels (bilinear)."""
    x = F.interpolate(logits[:, None].float(), (SAM_SIZE, SAM_SIZE), mode='bilinear', align_corners=False)
    return F.interpolate(x[..., :hw[0], :hw[1]], tuple(orig), mode='bilinear', align_corners=False)[:, 0]


@torch.no_grad()
def predict(sam, image, boxes, hw, orig, chunk=16):
    """Per-box logits at original resolution (K, H, W); the encoder runs once, the decoder in chunks of boxes."""
    emb = embed(sam, image[None])
    return torch.cat([to_original(decode(sam, emb, b), hw, orig) for b in boxes.split(chunk)])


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
