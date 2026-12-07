"""Sanity tests on synthetic data with a tiny randomly initialised SAM (CPU, no downloads).

    python -m pytest tests -q
"""
import copy
import fnmatch
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from transformers import SamConfig, SamModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fedmed_lora import data, model as M  # noqa: E402
from fedmed_lora.metrics import boundary, hd95, overlap  # noqa: E402
from train import fedavg, seg_loss  # noqa: E402

D, LAYERS, MLP, R = 64, 2, 128, 4
MCFG = dict(lora='dual', rank=R, alpha=R, train_decoder=False, grad_checkpointing=False)
DCFG = dict(windows=[[-160, 240], [-1350, 150], [-500, 1300]], slices_per_volume=2, augment=True)
PCFG = dict(expand_px=20, max_prompts=16, min_pixels_train=1)


def tiny_sam():
    torch.manual_seed(0)
    return SamModel(SamConfig(vision_config=dict(hidden_size=D, num_hidden_layers=LAYERS, num_attention_heads=2,
                                                 mlp_dim=MLP, global_attn_indexes=[1], initializer_range=0.02)))


@pytest.mark.parametrize('variant,n_hits,per_layer', [
    ('none', 0, 0), ('attn', LAYERS, 2 * R * (D + D)), ('mlp', 2 * LAYERS, R * (D + MLP) * 2),
    ('dual', 3 * LAYERS, 2 * R * (D + D) + 2 * R * (D + MLP))])
def test_injection_locations_frozen_weights_and_counts(variant, n_hits, per_layer):
    sam, hits = M.build_model(dict(MCFG, lora=variant), sam=tiny_sam())
    assert len(hits) == n_hits
    trainable = [n for n, p in sam.named_parameters() if p.requires_grad]
    assert all('lora' in n for n in trainable)  # everything original is frozen
    assert M.param_counts(sam)[1] == LAYERS * per_layer  # r * (d_in + d_out) per adapted projection
    if variant in ('attn', 'dual'):
        assert all(isinstance(layer.attn.qkv, M.LoRAQV) for layer in sam.vision_encoder.layers)
    if variant in ('mlp', 'dual'):
        assert all(isinstance(layer.mlp.lin1, M.LoRALinear) and isinstance(layer.mlp.lin2, M.LoRALinear)
                   for layer in sam.vision_encoder.layers)


def test_full_finetuning_trains_encoder_and_decoder_only():
    sam, hits = M.build_model(dict(MCFG, lora='full'), sam=tiny_sam())
    trainable = {n.split('.')[0] for n, p in sam.named_parameters() if p.requires_grad}
    assert trainable == {'vision_encoder', 'mask_decoder'} and len(hits) == 2
    assert not any(p.requires_grad for p in sam.prompt_encoder.parameters())


def test_zero_init_matches_pretrained():
    base = tiny_sam().eval()
    sam, _ = M.build_model(MCFG, sam=copy.deepcopy(base))
    x = torch.randn(1, 3, 1024, 1024)
    with torch.no_grad():
        assert torch.allclose(M.embed(base, x), M.embed(sam.eval(), x), atol=1e-6)


def synthetic_slice(h=40, w=48):
    hu = np.full((h, w), -1000, np.float32)
    lab = np.zeros((h, w), np.uint8)
    hu[5:30, 6:40] = 40
    lab[8:20, 10:22] = 1
    lab[22:28, 25:38] = 2
    return hu, lab


def test_forward_backward_shapes_loss_and_gradients():
    sam, _ = M.build_model(MCFG, sam=tiny_sam())
    hu, lab = synthetic_slice()
    s = data.make_sample(hu, lab, (1.5, 1.0), DCFG, PCFG, np.random.default_rng(0), train=True)
    assert s['image'].shape == (3, 1024, 1024) and s['boxes'].shape == (2, 4)
    logits = M.to_original(M.decode(sam, M.embed(sam, s['image'][None]), s['boxes']), s['hw'], s['orig'])
    assert logits.shape == (2, 40, 48)
    loss, ce, dice = seg_loss(logits, s['masks'], 1.0, 1.0)
    assert torch.isfinite(loss)
    loss.backward()
    for n, p in sam.named_parameters():
        assert (p.grad is not None) == ('lora' in n), n
    assert any(p.grad.abs().sum() > 0 for n, p in sam.named_parameters() if n.endswith('.A'))


def test_class_tokens_and_decoder_lora_add_only_their_own_trainables():
    sam, hits = M.build_model(dict(MCFG, class_tokens=5, decoder_lora_rank=2), sam=tiny_sam())
    dec = [m for m in sam.mask_decoder.modules() if isinstance(m, M.LoRALinear)]
    assert len(dec) == 14  # Q and V of SAM's 7 decoder attentions (3 per two-way layer, plus the final one)
    new = {n for n, p in sam.named_parameters() if p.requires_grad and not n.startswith('vision_encoder')}
    assert new == {'class_tokens'} | {f'mask_decoder.{n}' for n, p in sam.mask_decoder.named_parameters() if 'lora' in n}
    assert sam.class_tokens.shape == (6, 256)  # row 0 unused: class ids index it directly
    assert sum(m.lora.A.numel() + m.lora.B.numel() for m in dec) == sum(2 * (m.base.in_features + m.base.out_features)
                                                                         for m in dec)


def test_class_token_decoding_with_and_without_boxes():
    plain, _ = M.build_model(MCFG, sam=tiny_sam())
    sam, _ = M.build_model(dict(MCFG, class_tokens=5, decoder_lora_rank=2), sam=tiny_sam())
    emb = torch.randn(1, 256, 64, 64)
    boxes = torch.tensor([[100., 120, 400, 380], [float('nan')] * 4, [500., 500, 700, 800]])
    classes = torch.tensor([1, 4, 2])
    assert torch.equal(M.decode(plain, emb, boxes[[0]], classes[[0]]), M.decode(plain, emb, boxes[[0]]))  # no tokens: as before
    out = M.decode(sam, emb, boxes, classes)
    assert out.shape == (3, 256, 256) and torch.isfinite(out).all()
    for k in range(3):  # prompts do not interact, whether or not their neighbours have a box
        assert torch.allclose(out[k], M.decode(sam, emb, boxes[[k]], classes[[k]])[0], atol=1e-5)
    assert not torch.allclose(out[1], M.decode(sam, emb, boxes[[1]], torch.tensor([3]))[0])  # the token matters
    out.sum().backward()
    used = sam.class_tokens.grad.abs().sum(1) > 0
    assert used.tolist() == [False, True, True, False, True, False]  # only the prompted classes' tokens learn


def test_presence_head_adds_only_its_own_trainables_and_scores_every_class():
    base, _ = M.build_model(dict(MCFG, class_tokens=5, decoder_lora_rank=2), sam=tiny_sam())
    sam, hits = M.build_model(dict(MCFG, class_tokens=5, decoder_lora_rank=2, presence=True), sam=tiny_sam())
    new = ({n for n, p in sam.named_parameters() if p.requires_grad}
           - {n for n, p in base.named_parameters() if p.requires_grad})
    assert new and all(n.startswith('presence_head.') for n in new) and sam.presence and not base.presence
    emb = torch.randn(1, 256, 64, 64)
    p = M.presence(sam, emb)
    assert p.shape == (5,) and torch.isfinite(p).all()  # one logit per class 1..5
    p[2].backward()  # class 3's presence trains the head, never the class tokens (queries enter detached)
    assert all(q.grad is not None for q in sam.presence_head.parameters()) and sam.class_tokens.grad is None
    loc, _ = M.build_model(dict(MCFG, class_tokens=5, decoder_lora_rank=2, presence=True, locate=True), sam=tiny_sam())
    p, coarse = M.presence(loc, emb, coarse=True)
    assert p.shape == (5,) and coarse.shape == (5, 64, 64) and M.presence(sam, emb, coarse=True)[1] is None
    coarse[1].sum().backward()  # a coarse mask trains its own readout and the pixel features, not the tokens
    assert loc.presence_head.mask[0].weight.grad is not None and loc.presence_head.pix[0].weight.grad is not None
    assert loc.class_tokens.grad is None
    with pytest.raises(AssertionError):
        M.build_model(dict(MCFG, class_tokens=5, locate=True), sam=tiny_sam())  # locate needs the presence head
    own, _ = M.build_model(dict(MCFG, class_tokens=5, decoder_lora_rank=2, presence=True, presence_queries=True),
                           sam=tiny_sam())
    assert own.presence_head.query.shape == own.class_tokens.shape and not own.presence_head.query.any()  # starts at 0
    M.presence(own, emb)[2].backward()  # class 3's own query row learns, the shared class tokens do not
    assert own.presence_head.query.grad.abs().sum(1).nonzero().flatten().tolist() == [3] and own.class_tokens.grad is None


def test_head_lr_mult_scales_only_the_presence_head():
    from types import SimpleNamespace
    from train import Trainer
    sam, _ = M.build_model(dict(MCFG, class_tokens=5, presence=True, locate=True, presence_queries=True), sam=tiny_sam())
    params = [p for p in sam.parameters() if p.requires_grad]
    opt = Trainer.optimizer(SimpleNamespace(cfg={'train': dict(lr=1e-4, weight_decay=0.01, head_lr_mult=3)},
                                            params=params, sam=sam))
    assert [g['lr'] for g in opt.param_groups] == pytest.approx([1e-4, 3e-4])
    assert {id(p) for p in opt.param_groups[1]['params']} == {id(p) for p in sam.presence_head.parameters()}
    plain = Trainer.optimizer(SimpleNamespace(cfg={'train': dict(lr=1e-4, weight_decay=0.01)}, params=params, sam=sam))
    assert len(plain.param_groups) == 1  # default: one group, as optimiser states saved before the option


def test_keep_last_scores_the_final_model_and_never_stops_early(tmp_path):
    from types import SimpleNamespace
    from train import Trainer
    sam, _ = M.build_model(dict(MCFG), sam=tiny_sam())
    for keep, saved, stop in (('best', [True, False, False], [False, False, True]),
                              ('last', [True, True, True], [False, False, False])):
        tr = SimpleNamespace(cfg={'train': dict(select_metric='dice_pairs', min_delta=0.001, patience=2, keep=keep)},
                             best=-1.0, ref=-float('inf'), bad=0, sam=sam, out=tmp_path, step=0, hours=0.0,
                             write=lambda **kw: None)
        got = [(Trainer.select(tr, dict(dice_pairs=d, dice_macro=d, per_class={})), tr.saved) for d in (0.8, 0.7, 0.75)]
        assert [s for _, s in got] == saved and [x for x, _ in got] == stop and tr.best == 0.8  # best: the best score


def test_coarse_targets_are_class_shares_of_the_embedding_grid():
    lab = np.zeros((128, 128), np.uint8)  # 128 px fill the 1024 frame: one grid cell = 2 x 2 pixels
    lab[:3, :3] = 2
    lab[100:, 100:] = 9  # beyond num_classes: background here
    t = data.coarse_target(lab, (1024, 1024), 3)
    assert t.shape == (3, 64, 64) and t.dtype == torch.float16
    assert t[1, 0, 0] == 1 and t[1, 0, 1] == 0.5 and t[1, 1, 1] == 0.25 and t[1].sum() == 9 / 4
    assert t[0].sum() == 0 and t[2].sum() == 0
    t = data.coarse_target(lab, (1024, 600), 3)  # a slice narrower than the frame: only its part of the grid
    assert t.shape == (3, 64, 38)
    hu, lab = synthetic_slice(160, 192)  # >= 64 px a side: a pixel centre in every grid cell
    s = data.make_sample(hu, lab, (1.0, 1.0), dict(DCFG, augment=False), dict(PCFG, locate=True, num_classes=3),
                         np.random.default_rng(0), train=True)
    assert s['coarse'].shape[0] == 3 and torch.allclose(s['coarse'].float().sum((1, 2)) * (16 * 16) * lab.size / (
        s['hw'][0] * s['hw'][1]), torch.tensor([(lab == c).sum() for c in (1, 2, 3)], dtype=torch.float), rtol=0.1)


def test_locate_loss_learns_only_where_presence_is_known():
    from train import locate_loss
    coarse = torch.randn(4, 64, 64, requires_grad=True)
    target = torch.zeros(4, 40, 30)
    target[0, 5:9, 5:9] = 1
    target[3, 20:30, 10:20] = 1
    ptarget = torch.tensor([1, 0, -1, 1], dtype=torch.int8)  # class 3 unknown (not annotated here, or a speck)
    loss = locate_loss(coarse, target, ptarget)
    loss.backward()
    assert torch.isfinite(loss) and coarse.grad[2].abs().sum() == 0  # unknown: no gradient
    assert coarse.grad[:, 40:].abs().sum() == 0 and coarse.grad[:, :, 30:].abs().sum() == 0  # outside the slice: none
    assert coarse.grad[1].abs().sum() > 0  # known absent: pushed down everywhere on the slice
    perfect = torch.nn.functional.pad(torch.where(target > 0, 30.0, -30.0), (0, 34, 0, 24))
    assert locate_loss(perfect, target, ptarget) < 0.01 < loss


def test_presence_targets_know_absence_only_where_the_class_is_annotated():
    counts = np.bincount(np.repeat([0, 1, 3, 4], [50, 30, 5, 40]))  # classes 1 and 4 on the slice, 3 only a speck
    t = data.presence_target(counts, np.array([1, 2, 3]), 5, min_px=10)
    assert t.tolist() == [1, 0, -1, -1, -1]  # 4 and 5 are not annotated here: unknown, even though 4 shows (masked)
    assert data.presence_target(counts, None, 5, 10).tolist() == [1, 0, -1, 1, 0]  # every class annotated
    assert data.presence_target(counts, np.array([1, 2, 3]), 5, 10, naive=True).tolist() == [1, 0, -1, 1, 0]


def test_presence_loss_learns_masks_from_targets_and_presence_from_known_classes():
    from train import presence_seg_loss
    logits, plog = torch.randn(3, 8, 8, requires_grad=True), torch.randn(4, requires_grad=True)
    target = torch.zeros(3, 8, 8)
    target[0, :3], target[2, 2:5] = 1, 1  # prompt 1: an empty target (a negative token prompt)
    ptarget = torch.tensor([1, 0, -1, 1], dtype=torch.int8)  # class 3 unknown
    loss, ce, dice, pres = presence_seg_loss(logits, plog, target, ptarget, 1.0, 1.0, 2.0)
    assert torch.allclose(loss - 2 * pres, seg_loss(logits[[0, 2]], target[[0, 2]], 1.0, 1.0)[0])  # no mask loss on empty
    assert torch.allclose(pres, torch.nn.functional.binary_cross_entropy_with_logits(plog[[0, 1, 3]], torch.tensor([1., 0, 1])))
    loss.backward()
    assert logits.grad[1].abs().sum() == 0 and plog.grad[2] == 0  # unknown presence: no gradient


def test_presence_distillation_teaches_only_what_the_teacher_confidently_finds(monkeypatch):
    import contextlib
    import types
    import train
    asked = []

    def presence(sam, emb, coarse=False):  # classes 1..7: the teacher is sure of 5, unsure of 6, finds 4 and 7 absent
        p = torch.tensor([-4., -4, -4, -4, 4, 0, -4]) if sam == 'teacher' else torch.zeros(7, requires_grad=True)
        return (p, None) if coarse else p

    def decode(sam, emb, boxes, classes):  # every class has a large mask
        if sam != 'teacher':
            asked.append(sorted(classes.tolist()))
        return torch.full((len(classes), 256, 256), 4.0, requires_grad=sam != 'teacher')
    monkeypatch.setattr(train.M, 'presence', presence)
    monkeypatch.setattr(train.M, 'decode', decode)
    monkeypatch.setattr(train.M, 'embed', lambda sam, x: None)
    tr = types.SimpleNamespace(cfg={'federated': {}}, sam=types.SimpleNamespace(presence=True), teacher='teacher',
                               dev=torch.device('cpu'), amp=contextlib.nullcontext)
    tr.distill_present = types.MethodType(train.Trainer.distill_present, tr)
    kd = train.Trainer.distill_loss(tr, torch.zeros(3, 8, 8), None, [4, 5, 6, 7])
    assert asked == [[5]] and torch.isfinite(kd)  # never "absent" (4, 7) and never what the teacher is unsure of (6)
    tr.cfg['federated']['distill_conf'] = 0.999
    assert train.Trainer.distill_loss(tr, torch.zeros(3, 8, 8), None, [4, 5, 6, 7]) is None  # nothing confident: no loss


def test_presence_along_z_keeps_each_structure_one_stretch():
    from evaluate import z_runs
    p = np.zeros((12, 2), np.float32)
    p[1, 0] = 0.9  # class 1: an isolated detection, then a stretch with a one-slice gap
    p[[5, 6, 8, 9, 10], 0] = 0.9
    p[[3, 4], 1] = 0.9  # class 2: one short stretch
    keep = z_runs(p, 0.5, k=1)
    assert np.flatnonzero(keep[:, 0]).tolist() == [5, 6, 7, 8, 9, 10] and keep[[3, 4], 1].all()
    assert np.flatnonzero(z_runs(p, 0.5, k=0)[:, 0]).tolist() == [8, 9, 10]  # no smoothing: the longest raw run


def test_automatic_mode_decodes_only_classes_the_presence_head_finds(monkeypatch):
    import types
    import evaluate
    decoded = []

    def decode(sam, emb, boxes, classes):  # every class predicts a large mask
        decoded.extend(classes.tolist())
        return torch.full((len(classes), 256, 256), 5.0)
    monkeypatch.setattr(evaluate.M, 'decode', decode)
    cmap = [None]
    monkeypatch.setattr(evaluate.M, 'presence', lambda sam, emb, coarse=False: (torch.tensor([-3., 3, -3]), cmap[0]))
    sam = types.SimpleNamespace(class_tokens=torch.zeros(4, 8), presence=True)  # only class 2 is there
    ids, logits = evaluate.auto_slice(sam, None, (1024, 1024), (64, 64), torch.device('cpu'))
    assert ids == [2] and logits.shape == (1, 64, 64) and set(decoded) == {2}
    assert evaluate.auto_slice(sam, None, (1024, 1024), (64, 64), torch.device('cpu'), threshold=0.99)[0] == []
    sam.presence = False  # without a presence head: as before, every class with a large enough mask
    assert evaluate.auto_slice(sam, None, (1024, 1024), (64, 64), torch.device('cpu'))[0] == [1, 2, 3]
    boxes = []
    monkeypatch.setattr(evaluate.M, 'decode', lambda sam, emb, b, c: boxes.append(b) or torch.full((len(c), 256, 256), 5.0))
    cmap[0] = torch.full((3, 64, 64), -9.0)  # model.locate: class 2's coarse mask covers grid cells 8-15 x 16-31
    cmap[0][1, 8:16, 16:32] = 9.0
    cmap[0][1, 60, 60] = 9.0  # and a speck far away (under 10 % of the main region: not boxed)
    sam.presence = True
    ids, _ = evaluate.auto_slice(sam, None, (1024, 1024), (64, 64), torch.device('cpu'), margin=0.0)
    assert ids == [2] and len(boxes) == 1  # no token-alone decoding: the one decode is stage 2
    assert np.allclose(boxes[0][0].numpy(), [16 * 16, 8 * 16, 32 * 16, 16 * 16], atol=48)  # the box of the coarse region
    cmap[0][1] = -4.0  # a near-empty coarse map (peak 0.018): a box from it would land on noise, so nothing is decoded
    assert evaluate.auto_slice(sam, None, (1024, 1024), (64, 64), torch.device('cpu'))[0] == []
    assert evaluate.auto_slice(sam, None, (1024, 1024), (64, 64), torch.device('cpu'), floor=0.0)[0] == [2]
    sam.presence_head = torch.nn.Module()  # no coarse-mask head: 3D self-prompting must refuse, not run per slice
    with pytest.raises(SystemExit, match='auto_3d'):
        evaluate.sam_predict(sam, None, np.zeros((2, 8, 8), np.uint8), (1.0, 1.0, 1.0), ['auto'], 0, {},
                             {'auto_3d': True}, torch.device('cpu'), None)


def test_threshold_sweep_reproduces_automatic_mode_per_setting(monkeypatch):
    import types
    import evaluate
    monkeypatch.setattr(evaluate.M, 'decode', lambda sam, emb, b, c: b[:, :1, None].repeat(1, 256, 256) / 100)  # logits
    coarse = torch.full((3, 64, 64), -9.0)  # follow the box, so a different box gives different logits
    coarse[0, 8:16, 16:32], coarse[1, 30:40, 30:50], coarse[2, 2:6, 2:6] = 9.0, 0.0, 9.0
    coarse[1, 33:37, 35:45] = 4.0  # class 2: a ridge above a plateau, so the region fraction matters
    pres = torch.tensor([2.0, 0.0, -1.0])  # presence 0.88, 0.5, 0.27
    monkeypatch.setattr(evaluate.M, 'presence', lambda sam, emb, coarse_=False, **k: (pres, coarse))
    sam = types.SimpleNamespace(class_tokens=torch.zeros(4, 8), presence=True)
    dev, hw, shape = torch.device('cpu'), (1024, 1024), (64, 64)
    sweep = {f'auto_t{t}_r{f}': (t, f) for t in (0.1, 0.3, 0.6, 0.9) for f in (0.3, 0.5, 0.7)}
    got = evaluate.auto_variants(sam, None, hw, shape, dev, sweep)
    for t in (0.1, 0.3, 0.6, 0.9):  # region fraction 0.5 is auto_slice's rule: identical classes and logits
        ids, logits = evaluate.auto_slice(sam, None, hw, shape, dev, threshold=t)
        gi, gl = got[f'auto_t{t}_r0.5']
        assert gi == ids and (logits is None) == (gl is None) and (gl is None or torch.equal(gl, logits))
    assert got['auto_t0.9_r0.5'] == ([], None) and got['auto_t0.1_r0.5'][0] == [1, 2, 3]
    assert not torch.equal(got['auto_t0.1_r0.3'][1][1], got['auto_t0.1_r0.7'][1][1])  # class 2's box depends on the fraction
    assert evaluate.variant('auto_t0.2', 0.3) == (0.2, 0.5) and evaluate.variant('auto_r0.7', 0.3) == (0.3, 0.7)
    assert evaluate.variant('auto', 0.3) is None and evaluate.variant('auto_PB', 0.3) is None
    assert all(evaluate.self_prompted(m) for m in ('auto', 'auto_P', 'hybrid', 'auto_t0.1_r0.3'))
    assert not any(evaluate.self_prompted(m) for m in ('oracle', 'pred3d', 'box3d'))


def test_hybrid_mode_takes_level_boxes_from_the_labeller_and_self_prompts_the_rest(monkeypatch):
    import contextlib
    import types
    import evaluate
    calls = []

    def decode(sam, emb, boxes, classes):
        calls.extend(int(c) for c in classes)
        return torch.full((len(classes), 256, 256), 5.0)
    monkeypatch.setattr(evaluate.M, 'decode', decode)
    monkeypatch.setattr(evaluate.M, 'embed', lambda sam, image: None)
    monkeypatch.setattr(evaluate.data, 'sam_image', lambda *a, **k: torch.zeros(3, 8, 8))
    coarse = torch.full((3, 64, 64), -9.0)
    coarse[:, 8:16, 16:32] = 9.0
    monkeypatch.setattr(evaluate.M, 'presence', lambda sam, emb, coarse_=False, **k: (torch.tensor([3., 3, -3]), coarse))
    sam = types.SimpleNamespace(class_tokens=torch.zeros(4, 8), presence=True)
    lab = np.zeros((1, 64, 64), np.uint8)
    box = np.zeros((1, 64, 64), np.uint8)
    box[0, 10:20, 10:20] = 3  # the labeller finds class 3 (a "level") on the slice
    preds = evaluate.sam_predict(sam, np.zeros((1, 64, 64)), lab, (1.0, 1.0, 1.0), ['hybrid'], 0, {'windows': []},
                                 {'presence_threshold': 0.3, 'expand_px': 0}, torch.device('cpu'), contextlib.nullcontext,
                                 box, torch.tensor([1, 3]))
    # classes 1 and 3 are levels: 1, found by the presence head, is not self-prompted; 3 comes from the labeller's box
    assert sorted(set(calls)) == [2, 3] and set(np.unique(preds['hybrid'])) <= {0, 2, 3}


def test_automatic_mode_diagnostics_swap_in_reference_presence_and_boxes(monkeypatch):
    import types
    import evaluate
    calls = []

    def decode(sam, emb, boxes, classes):  # records (class, box kind) per prompt
        calls.extend((int(c), 'ref' if float(b[0]) == 100 else 'own') for b, c in zip(boxes, classes))
        return torch.full((len(classes), 256, 256), 5.0)
    monkeypatch.setattr(evaluate.M, 'decode', decode)
    coarse = torch.full((3, 64, 64), -9.0)
    coarse[:, 8:16, 16:32] = 9.0  # every class has a coarse region (its "own" box)
    monkeypatch.setattr(evaluate.M, 'presence',
                        lambda sam, emb, coarse_=False, **k: (torch.tensor([-3., 3, 3]), coarse) if (coarse_ or k.get('coarse'))
                        else torch.tensor([-3., 3, 3]))  # the head finds classes 2 and 3
    sam = types.SimpleNamespace(class_tokens=torch.zeros(4, 8), presence=True)
    ref = ([1, 2], torch.tensor([[100., 100, 200, 200], [100., 100, 200, 200]]))  # on the slice: classes 1 and 2
    for mode, want in [('auto_P', {(1, 'own'), (2, 'own')}), ('auto_PB', {(1, 'ref'), (2, 'ref')}),
                       ('auto_B', {(2, 'ref'), (3, 'own')})]:  # class 3: a false positive, decoded with its own box
        calls.clear()
        preds = {mode: np.zeros((1, 64, 64), np.int64)}
        evaluate.diagnose(sam, None, (1024, 1024), (64, 64), torch.device('cpu'), ref, [mode], preds, 0, 0.3, 0.05)
        assert set(calls) == want, mode
        assert set(np.unique(preds[mode])) <= {0} | {c for c, _ in want}


def test_3d_self_prompting_keeps_one_connected_structure_per_class():
    from evaluate import boxes_3d_auto
    prob, grid = np.zeros((6, 3), np.float32), np.zeros((6, 3, 64, 64), np.float16)
    prob[1:6, 0] = 0.9
    grid[1:5, 0, 10:15, 20:30] = 0.9  # class 1: one structure on slices 1-4 (grid rows 10-14, columns 20-29)
    grid[5, 0, 50, 50] = 0.9  # and a stray on slice 5, not connected to it
    prob[:, 1], grid[:, 1, 30:40, 30:40] = 0.2, 0.9  # class 2: presence never above the threshold
    prob[2, 2], grid[2, 2, 5, 5:9] = 0.9, 0.3  # class 3: thin (share 0.3 at most): above half its peak still counts
    out = boxes_3d_auto(prob, grid, 0.5, (1024, 1024), (128, 128))  # one grid cell = 2 x 2 original pixels
    assert sorted(out) == [1, 2, 3, 4] and all(c != 2 for f in out.values() for c, _ in f)
    assert out[1] == [(1, (40, 20, 59, 29))] and out[2][1] == (3, (10, 10, 17, 11))
    assert boxes_3d_auto(prob, grid, 0.95, (1024, 1024), (128, 128)) == {}
    flat, on = np.full((2, 1, 64, 64), 0.02, np.float16), np.full((2, 1), 0.9, np.float32)  # present, near-empty map
    assert boxes_3d_auto(on, flat, 0.5, (1024, 1024), (128, 128)) == {}  # under the floor: no box at all
    assert sorted(boxes_3d_auto(on, flat, 0.5, (1024, 1024), (128, 128), floor=0.0)) == [0, 1]


def test_partial_labels_and_prompt_kinds():
    hu, lab = synthetic_slice()
    rng = np.random.default_rng(0)
    s = data.make_sample(hu, lab, (1.0, 1.0), dict(DCFG, augment=False), PCFG, rng, train=True, allowed={2})
    assert s['classes'].tolist() == [2] and s['masks'].shape[0] == 1  # class 1 is not annotated here: no prompt, no target
    assert data.make_sample(hu, lab, (1.0, 1.0), DCFG, PCFG, rng, train=True, allowed={5}) is None
    loose = {1: (0, 0, 47, 39), 2: (20, 20, 40, 30)}  # in-plane crops of 3D boxes
    for kind, check in [('none', lambda b: np.isnan(b).all()), ('loose', lambda b: b[0] == 0 and b[2] >= 1000),
                        ('tight', lambda b: np.isfinite(b).all())]:
        s = data.make_sample(hu, lab, (1.0, 1.0), dict(DCFG, augment=False), dict(PCFG, mix={kind: 1.0}), rng, train=True,
                             box3d=loose)
        assert s['boxes'].shape == (2, 4) and check(s['boxes'][0].numpy()), kind
    s = data.make_sample(hu, lab, (1.0, 1.0), dict(DCFG, augment=False), dict(PCFG, mix={'none': 1.0}), rng, train=False)
    assert np.isfinite(s['boxes'].numpy()).all()  # validation and test prompts never use the training mix


def test_boxes_prompts_and_geometry():
    hu, lab = synthetic_slice()
    boxes = data.class_boxes(lab)
    assert boxes == {1: (10, 8, 21, 19), 2: (25, 22, 37, 27)}
    assert data.class_boxes(np.zeros((5, 5), np.uint8)) == {}
    hw = data.resized_hw(40, 48, (1.5, 1.0))  # physical 60 x 48 mm -> 1024 x 819
    assert hw == (1024, 819)
    rng = np.random.default_rng(0)
    tight = data.to_sam_box(boxes[1], lab.shape, hw)
    for _ in range(50):
        e = data.to_sam_box(boxes[1], lab.shape, hw, rng, expand=20)
        assert e[0] <= tight[0] and e[1] <= tight[1] and e[2] >= tight[2] and e[3] >= tight[3]
        s = data.to_sam_box(boxes[1], lab.shape, hw, rng, shift=200)
        assert 0 <= s[0] <= s[2] <= hw[1] - 1 and 0 <= s[1] <= s[3] <= hw[0] - 1
    a_hu, a_lab = data.random_affine(hu, lab, rng)
    assert set(np.unique(a_lab)) <= {0, 1, 2} and a_hu.min() >= -1024.001


def test_fedavg_is_factorwise_weighted_mean():
    a = {'x.A': torch.ones(2, 2), 'x.B': torch.zeros(3)}
    b = {'x.A': torch.full((2, 2), 5.0), 'x.B': torch.ones(3)}
    g = fedavg([a, b], [1, 3])
    assert torch.allclose(g['x.A'], torch.full((2, 2), 4.0)) and torch.allclose(g['x.B'], torch.full((3,), 0.75))
    with pytest.raises(AssertionError):
        fedavg([a, {'x.A': torch.ones(2, 2)}], [1, 1])


def test_annotation_weights_make_partial_label_updates_unbiased():
    from train import annotation_weights
    w = annotation_weights({'A': {1, 2}, 'B': {2, 3}}, {'A': 1, 'B': 3}, 4)
    pi = np.array([0, 0.25, 1.0, 0.75, 0])  # share of the data annotated for each class
    effective = pi * w.numpy()  # what each class contributes to the aggregated update, per unit of its own gradient
    assert np.allclose(effective[1:4], effective[1]) and effective[4] == 0 and w[0] == 0  # every annotated class alike
    assert np.isclose((pi[1:4] * w.numpy()[1:4]).sum() / pi[1:4].sum(), 1)  # mean weight over annotated data is 1


def test_annotation_weights_power_interpolates_between_none_and_full():
    from train import annotation_weights
    args = ({'A': {1, 2}, 'B': {2, 3}}, {'A': 1, 'B': 3}, 4)
    full, half, none = (annotation_weights(*args, power=g).numpy() for g in (1.0, 0.5, 0.0))
    assert np.array_equal(full, annotation_weights(*args).numpy())  # gamma 1 = the paper's weights, bit for bit
    assert np.allclose(half[1:4], np.sqrt(full[1:4])) and np.allclose(none[1:4], 1)
    assert half[0] == none[0] == half[4] == none[4] == 0  # classes annotated nowhere stay at 0 for every gamma


def test_label_aware_rows_average_each_class_over_its_annotators_only():
    from train import label_aware_rows
    old = torch.zeros(5, 2)
    a, b = torch.full((5, 2), 1.0), torch.full((5, 2), 3.0)
    out = label_aware_rows([a, b], old, {'A': {1, 2}, 'B': {2, 3}}, ['A', 'B'], [1, 3])
    assert out[1].tolist() == [1, 1] and out[3].tolist() == [3, 3]  # one annotator: its token, undiluted
    assert out[2].tolist() == [2.5, 2.5] and out[4].tolist() == [0, 0] and out[0].tolist() == [0, 0]


def test_label_sets_resolve_patterns_and_groups(tmp_path):
    from train import resolve_label_sets
    names = ['background', 'rib_left_1', 'rib_right_1', 'liver', 'aorta']
    spec = tmp_path / 'sets.yaml'
    spec.write_text('groups:\n  bones: ["rib_*"]\nsites:\n  A: ["@bones", aorta]\n  B: ["*"]\n')
    assert resolve_label_sets(str(spec), ['A', 'B'], names) == {'A': {1, 2, 4}, 'B': {1, 2, 3, 4}}
    with pytest.raises(AssertionError):
        resolve_label_sets({'A': ['liver']}, ['A', 'B'], names)  # every site needs a label set


def test_frozen_factors_are_rebuilt_identically_and_not_trained():
    torch.manual_seed(1)
    a, _ = M.build_model(dict(MCFG, freeze=['*.B']), sam=tiny_sam())
    torch.manual_seed(2)
    b, _ = M.build_model(dict(MCFG, freeze=['*.B']), sam=tiny_sam())
    fa, fb = dict(a.named_parameters()), dict(b.named_parameters())
    frozen = [n for n in fa if n.endswith('.B')]
    assert frozen and all(torch.equal(fa[n], fb[n]) and not fa[n].requires_grad for n in frozen)  # FFA-LoRA: shared B
    assert all(p.requires_grad for n, p in fa.items() if n.endswith('.A'))


def test_iat_regulariser_is_zero_at_lora_init_and_trains_only_shared_factors():
    from train import SOR
    sam, _ = M.build_model(dict(MCFG, decoder_lora_rank=2), sam=tiny_sam())
    assert float(SOR(sam)()) == 0.0  # A starts at zero: no shared-factor direction yet (the paper's round 1)
    torch.manual_seed(1)
    with torch.no_grad():
        for m in sam.modules():
            if isinstance(m, M.LoRA):
                m.A.normal_(0, 0.1)  # a later round: anchors are non-zero
    sor = SOR(sam, rho=0.5)
    with torch.no_grad():
        for m in sam.modules():
            if isinstance(m, M.LoRA):
                m.A.add_(torch.randn_like(m.A) * 0.05)
                m.B.add_(torch.randn_like(m.B) * 0.05)
    loss = sor()
    assert torch.isfinite(loss) and 0 < float(loss) <= len(sor.layers)
    loss.backward()
    for n, p in sam.named_parameters():
        if '.lora' in n:
            enc = n.startswith('vision_encoder')
            shared = n.endswith('.A') if enc else n.endswith('.B')
            assert (p.grad is not None and p.grad.abs().sum() > 0) == shared, n  # gradient only on shared factors


def test_negatives_are_annotated_classes_absent_from_the_slice():
    _, lab = synthetic_slice()  # classes 1 and 2 on the slice
    assert data.absent_on_slice(lab, None, 4).tolist() == [3, 4]
    assert data.absent_on_slice(lab, np.array([2, 4]), 4).tolist() == [4]  # 3 is not annotated here: never a negative
    s = data.add_absent(data.make_sample(*synthetic_slice(), (1.0, 1.0), dict(DCFG, augment=False), PCFG,
                                         np.random.default_rng(0), train=True), [3, 4])
    assert s['masks'][2:].sum() == 0 and torch.isnan(s['boxes'][2:]).all()  # token alone, empty target


def test_naive_baseline_trains_unannotated_classes_as_absent():
    hu, lab = synthetic_slice()
    s = data.make_sample(hu, lab, (1.0, 1.0), dict(DCFG, augment=False), PCFG, np.random.default_rng(0), train=True,
                         allowed={1})
    s = data.add_absent(s, [2])
    assert s['classes'].tolist() == [1, 2] and s['masks'][1].sum() == 0 and torch.isnan(s['boxes'][1]).all()


def test_label_set_files_cover_every_structure():
    names_file = ROOT / 'data' / 'prepared' / 'classes.json'
    if not names_file.exists():
        pytest.skip('needs the prepared TotalSegmentator v3 data')
    from train import resolve_label_sets
    names = [n for n, i in sorted(json.loads(names_file.read_text()).items(), key=lambda kv: kv[1])]
    import yaml
    g = yaml.safe_load((ROOT / 'configs' / 'label_sets' / 'groups.yaml').read_text())
    member = [[k for k, pats in g.items() if any(fnmatch.fnmatchcase(n, p) for p in pats)] for n in names[1:]]
    assert all(len(m) == 1 for m in member)  # every structure in exactly one anatomical group
    for f in ['sa_p1', 'sa_p2', 'sa_p3_rho25', 'sa_p3_rho50', 'sa_p4']:
        sets = resolve_label_sets(str(ROOT / 'configs' / 'label_sets' / f'{f}.yaml'), ['J', 'other', 'unknown'], names)
        assert set().union(*sets.values()) == set(range(1, len(names)))  # every structure annotated somewhere
    p4 = yaml.safe_load((ROOT / 'configs' / 'label_sets' / 'sa_p4.yaml').read_text())['sites']
    sb = yaml.safe_load((ROOT / 'configs' / 'label_sets' / 'sb.yaml').read_text())['sites']
    assert p4['J'] == sb['totalseg'] == ['*']  # P4 = S-B's label structure on S-A's sites
    assert set(p4['other']) == set(sb['amos']) and set(p4['unknown']) == set(sb['pediatric'])
    sites = ['totalseg', 'amos', 'kits23', 'pediatric']  # S-B P2: disjoint, each external site within its real labels
    full, p2 = (resolve_label_sets(str(ROOT / 'configs' / 'label_sets' / f'{f}.yaml'), sites, names) for f in ('sb', 'sb_p2'))
    assert sum(map(len, p2.values())) == len(set().union(*p2.values())) == len(names) - 1
    assert all(p2[s] <= full[s] for s in sites) and len(p2['totalseg']) == len(names) - 1 - len(set().union(
        *(full[s] for s in sites[1:])))


def test_largest_components_keep_one_blob_per_class():
    from evaluate import largest_components
    pred = np.zeros((4, 10, 10), np.uint8)
    pred[0:3, 1:5, 1:5] = 2  # the organ
    pred[3, 8, 8] = 2  # a stray detection of the same class
    pred[1, 7:9, 1:3] = 3  # another class stays
    out = largest_components(pred)
    assert out[3, 8, 8] == 0 and (out == 2).sum() == 48 and (out == 3).sum() == 4


def test_assign_sites_merges_small_sites_and_falls_back():
    from train import assign_sites
    subjects = {f's{i}': dict(split=['train', 'test'][i % 2], meta_institute='ABC'[i % 3]) for i in range(18)}
    subjects['x'] = dict(split='excluded', meta_institute='A')
    subjects['s1']['meta_institute'] = 'D'  # D has a single test patient -> merged into "other"
    site, _ = assign_sites(subjects, 'institute', 4, 2, 0)
    assert 'x' not in site and site['s1'] == 'other' and {site[s] for s in subjects if s != 'x'} == {'A', 'B', 'C', 'other'}
    flat = {s: dict(r, meta_institute='') for s, r in subjects.items()}  # no usable column -> seeded random partition
    site, note = assign_sites(flat, 'institute', 3, 2, 0)
    assert set(site.values()) == {'site0', 'site1', 'site2'} and 'random' in note


def test_make_splits_holds_out_validation_per_institute():
    from prepare_data import make_splits
    recs = [dict(id=f's{i}', error='', mismatch=[], labelled_slices=5) for i in range(40)]
    meta = {f's{i}': dict(split='test' if i % 10 == 0 else 'train', institute='AB'[i % 2]) for i in range(40)}
    splits, note, _, leaks = make_splits(recs, meta, 0)  # official split without validation scans
    assert len(splits['test']) == 4 and not leaks and 'no validation' in note
    assert splits['val'] and not set(splits['val']) & set(splits['train'])
    for inst in 'AB':
        n_train = sum(meta[s]['institute'] == inst for s in splits['train'] + splits['val'])
        assert sum(meta[s]['institute'] == inst for s in splits['val']) == round(0.1 * n_train)


def write_sheared_nifti(path):
    """Minimal NIfTI-1 file whose sform has a shear, i.e. non-orthonormal direction cosines (qform unset)."""
    import struct
    hdr = bytearray(348)
    struct.pack_into('<i', hdr, 0, 348)
    struct.pack_into('<8h', hdr, 40, 3, 4, 5, 6, 1, 1, 1, 1)
    struct.pack_into('<hh', hdr, 70, 4, 16)  # int16
    struct.pack_into('<8f', hdr, 76, 1, 1.5, 1.5, 1.5, 0, 0, 0, 0)
    struct.pack_into('<ff', hdr, 108, 352, 1)  # vox_offset, scl_slope
    struct.pack_into('<hh', hdr, 252, 0, 1)  # qform_code 0, sform_code 1
    for off, row in ((280, (1.5, 0.3, 0, 0)), (296, (0, 1.5, 0, 0)), (312, (0, 0, 1.5, 0))):
        struct.pack_into('<4f', hdr, off, *row)
    hdr[344:348] = b'n+1\0'
    path.write_bytes(bytes(hdr) + bytes(4) + np.zeros((6, 5, 4), '<i2').tobytes())


def test_fetch_ct_retries_a_failed_read(tmp_path, monkeypatch):
    import io
    import fetch_ct
    calls = []

    class Zip:  # one CT; the mirror's first answer is a 500
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def namelist(self):
            return ['Totalsegmentator_dataset_v300/s0001/ct.nii.gz']

        def getinfo(self, name):
            return type('Info', (), {'file_size': 4})()

        def open(self, name):
            calls.append(name)
            if len(calls) == 1:
                raise fetch_ct.RemoteIOError('500 Server Error')
            return io.BytesIO(b'data')

    monkeypatch.setattr(fetch_ct, 'RemoteZip', lambda url: Zip())
    monkeypatch.setattr(fetch_ct.time, 'sleep', lambda s: None)
    monkeypatch.setattr(sys, 'argv', ['fetch_ct.py', '--part', '0', '--parts', '1', '--out', str(tmp_path)])
    fetch_ct.main()
    assert len(calls) == 2 and (tmp_path / 's0001' / 'ct.nii.gz').read_bytes() == b'data'


def test_non_orthonormal_header_is_readable(tmp_path):
    write_sheared_nifti(tmp_path / 'sheared.nii')
    assert sitk.ReadImage(str(tmp_path / 'sheared.nii')).GetSize() == (4, 5, 6)  # data.py sets the permissive reader


def test_pixel_norm_unit_scales_to_zero_one():
    hu, _ = synthetic_slice()
    x = data.sam_image(hu, DCFG['windows'], (40, 48), 'unit')
    assert 0 <= x.min() and x.max() <= 1 and x.max() > 0
    with pytest.raises(ValueError):
        data.sam_image(hu, DCFG['windows'], (40, 48), 'bogus')


def brute_hd95(p, g, sp):
    from scipy import ndimage
    pts = lambda m: np.argwhere(m & ~ndimage.binary_erosion(m)) * np.asarray(sp)
    a, b = pts(p), pts(g)
    dist = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return np.percentile(np.concatenate([dist.min(1), dist.min(0)]), 95)


def brute_nsd(p, g, sp, tol):
    from scipy import ndimage
    pts = lambda m: np.argwhere(m & ~ndimage.binary_erosion(m)) * np.asarray(sp)
    a, b = pts(p), pts(g)
    dist = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    return ((dist.min(1) <= tol).sum() + (dist.min(0) <= tol).sum()) / (len(a) + len(b))


def test_metrics():
    m = np.zeros((30, 30), bool)
    m[5:15, 5:15] = True
    assert overlap(m, m)['dice'] == 1 and hd95(m, m, (1, 1)) == 0
    e = overlap(np.zeros_like(m), m)
    assert e['dice'] == 0 and np.isnan(e['precision']) and np.isnan(hd95(np.zeros_like(m), m, (1, 1)))
    rng = np.random.default_rng(1)
    for _ in range(5):
        p = np.zeros((12, 25, 25), bool)
        g = np.zeros_like(p)
        p[rng.integers(0, 4):rng.integers(6, 12), 2:rng.integers(8, 20), 3:20] = True
        g[2:9, rng.integers(0, 6):18, rng.integers(0, 10):24] = True
        assert np.isclose(hd95(p, g, (2.5, 0.8, 1.2)), brute_hd95(p, g, (2.5, 0.8, 1.2)))
        assert np.isclose(boundary(p, g, (2.5, 0.8, 1.2), 3.0)[1], brute_nsd(p, g, (2.5, 0.8, 1.2), 3.0))
    assert boundary(m, m, (1, 1), 3.0) == (0.0, 1.0) and boundary(np.zeros_like(m), m, (1, 1), 3.0)[1] == 0.0
    assert np.isnan(boundary(m, np.zeros_like(m), (1, 1), 3.0)[1])  # empty reference: not evaluable


def test_score_volume_crops_match_whole_arrays():
    """Scoring each structure on its crop gives exactly the metrics of the whole slices and volume."""
    from evaluate import score_volume
    lab = np.zeros((6, 30, 32), np.uint8)
    lab[0:4, 0:9, 0:12], lab[2:6, 20:30, 25:32], lab[1:5, 10:18, 5:20] = 1, 2, 3  # 1 and 2 touch the borders
    pred = np.roll(lab, (0, 2, -1), (0, 1, 2))  # wraps around: structures split across opposite borders
    pred[3][pred[3] == 3] = 0  # structure 3 missed on one slice
    pred[5, :3, :3] = 4  # a false positive absent from the reference
    sp, preds = (2.0, 0.8, 1.1), {'shifted': pred, 'perfect': lab}
    rows, pairs = score_volume('s', 'A', lab, preds, sp, {c: f'c{c}' for c in range(5)}, 1.5)
    want = []
    for m, p in preds.items():
        for c in sorted((set(np.unique(lab)) | set(np.unique(p))) - {0}):
            want.append((m, c, *overlap(p == c, lab == c).values(), *boundary(p == c, lab == c, sp, 1.5)))
        assert set(pairs[m]) == {1, 2, 3}
        for c, acc in pairs[m].items():
            zs = [z for z in range(len(lab)) if (lab[z] == c).any()]
            per = [(overlap(p[z] == c, lab[z] == c)['dice'], *boundary(p[z] == c, lab[z] == c, sp[1:], 1.5)) for z in zs]
            assert acc == [len(zs), sum(d for d, _, _ in per), sum(h for _, h, _ in per if not np.isnan(h)),
                           sum(not np.isnan(h) for _, h, _ in per), sum(n for _, _, n in per),
                           sum(not (p[z] == c).any() for z in zs)]
    got = [(r['mode'], r['class_id'], r['dice'], r['iou'], r['precision'], r['recall'], r['hd95_mm'], r['nsd']) for r in rows]
    np.testing.assert_equal(got, want)


def write_nii(arr, path, spacing, direction):
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetDirection(direction)
    sitk.WriteImage(img, str(path), True)


@pytest.fixture(scope='module')
def dataset(tmp_path_factory):
    """8 tiny TotalSegmentator-style subjects (one stored RAS, one with a mask on the wrong grid) + meta.csv."""
    root = tmp_path_factory.mktemp('ts')
    rng = np.random.default_rng(0)
    rows = ['image_id;split;institute']
    for i in range(8):
        sid = f's{i:04d}'
        (root / sid / 'segmentations').mkdir(parents=True)
        ct = rng.normal(0, 30, (6, 40, 48)).astype(np.int16)
        ct[:, :, :4] = -1024
        direction = (-1, 0, 0, 0, -1, 0, 0, 0, 1) if i == 1 else (1, 0, 0, 0, 1, 0, 0, 0, 1)
        write_nii(ct, root / sid / 'ct.nii.gz', (1.0, 1.5, 2.5), direction)
        for name, (zs, ys, xs) in {'liver': ((1, 5), (8, 20), (10, 22)), 'spleen': ((0, 3), (22, 28), (25, 38)),
                                   'aorta': ((2, 6), (2, 6), (40, 46))}.items():
            mk = np.zeros(ct.shape, np.uint8)
            mk[slice(*zs), slice(*ys), slice(*xs)] = 1
            if i == 7 and name == 'aorta':
                mk = mk[:, :, :-1]  # wrong grid -> subject must be excluded
            write_nii(mk, root / sid / 'segmentations' / f'{name}.nii.gz', (1.0, 1.5, 2.5), direction)
        rows.append(f'{sid};{["train", "train", "train", "train", "val", "test", "test", "train"][i]};{"AB"[i % 2]}')
    (root / 'meta.csv').write_text('\n'.join(rows) + '\n')
    prep = root.parent / 'prep'
    subprocess.run([sys.executable, 'prepare_data.py', '--root', str(root), '--out', str(prep), '--workers', '2'],
                   cwd=ROOT, check=True)
    return root, prep


def test_prepare_alignment_label_ids_and_no_leakage(dataset):
    root, prep = dataset
    classes = json.loads((prep / 'classes.json').read_text())
    assert classes == {'background': 0, 'aorta': 1, 'liver': 2, 'spleen': 3}
    splits = json.loads((prep / 'splits.json').read_text())['splits']
    assert 's0007' not in sum(splits.values(), [])  # mask grid mismatch -> excluded
    assert not (set(splits['train']) & set(splits['val']) | set(splits['train']) & set(splits['test'])
                | set(splits['val']) & set(splits['test']))
    for sid in ('s0000', 's0001'):  # s0001 is stored RAS: masks and labels must still line up after reorientation
        lab, _ = data.read_lps(prep / 'labels' / f'{sid}.nii.gz')
        liver, _ = data.read_lps(root / sid / 'segmentations' / 'liver.nii.gz')
        ct, _ = data.read_lps(root / sid / 'ct.nii.gz')
        assert lab.shape == ct.shape and set(np.unique(lab)) <= {0, 1, 2, 3}
        assert np.array_equal(lab == 2, liver > 0)
    with open(prep / 'subjects.csv') as f:
        rows = {r['id']: r for r in csv.DictReader(f)}
    assert rows['s0007']['split'] == 'excluded' and rows['s0000']['meta_institute'] == 'A'
    assert '# Dataset audit' in (prep / 'audit.md').read_text()


def test_end_to_end_train_federated_and_evaluate(dataset, tmp_path):
    root, prep = dataset
    ck = tmp_path / 'sam'
    tiny_sam().save_pretrained(ck)
    common = ['--set', f'data.root={root.as_posix()}', f'data.prepared={prep.as_posix()}', f'model.checkpoint={ck.as_posix()}',
              'model.revision=null', f'model.rank={R}', 'train.max_steps=2', 'train.val_every=1', 'train.val_slices=2',
              'train.val_slices_per_volume=1', 'train.num_workers=0', 'train.log_every=1', 'train.amp=none',
              'federated.local_steps=1', 'federated.min_test=1', 'federated.mu=0.01']
    for mode in ('central', 'federated', 'local'):
        run = tmp_path / 'runs' / mode
        subprocess.run([sys.executable, 'train.py', '--out', str(run), '--mode', mode, *common], cwd=ROOT, check=True)
        assert json.loads((run / 'summary.json').read_text())['steps'] >= 1
        assert (run / 'best.pt').exists() == (mode != 'local')
    for mode in ('federated', 'local'):
        sites = json.loads((tmp_path / 'runs' / mode / 'sites.json').read_text())
        assert set(sites['site_of'].values()) == {'A', 'B'} and sites['aggregate'] == (mode == 'federated')
    assert all((tmp_path / 'runs' / 'local' / 'sites' / f).exists() for f in ('A.pt', 'B.pt'))  # one model per site
    per_site = json.loads((tmp_path / 'runs' / 'local' / 'summary.json').read_text())['per_site']
    assert {s: v['steps'] for s, v in per_site.items()} == {'A': 2, 'B': 2}  # every site trains its own full budget
    # partial labels: A annotates liver + aorta, B spleen + aorta; class tokens, prompt mix, label-aware aggregation,
    # annotation reweighting and distillation from round 1 on
    partial = [*common, 'model.class_tokens=3', 'model.decoder_lora_rank=2', 'prompt.mix={tight: 0.5, none: 0.5}',
               'federated.label_sets={A: [liver, aorta], B: [spleen, aorta]}', 'federated.aggregate=label_aware',
               'federated.reweight=true', 'federated.distill=0.5', 'federated.distill_after=0', 'federated.mu=0']
    for mode in ('central', 'federated', 'local'):
        run = tmp_path / 'runs' / f'partial_{mode}'
        subprocess.run([sys.executable, 'train.py', '--out', str(run), '--mode', mode, *partial], cwd=ROOT, check=True)
        assert json.loads((run / 'summary.json').read_text())['steps'] >= 1
    sites = json.loads((tmp_path / 'runs' / 'partial_federated' / 'sites.json').read_text())
    assert sites['label_sets'] == {'A': [1, 2], 'B': [1, 3]}
    log = [json.loads(x) for x in (tmp_path / 'runs' / 'partial_federated' / 'log.jsonl').read_text().splitlines()]
    assert any('val_per_site' in r for r in log)  # each site validated on its own labels
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(tmp_path / 'runs' / 'partial_federated'), '--split',
                    'test', '--prompts', 'auto', 'oracle', '--max-volumes', '1', '--save-nifti', '0', '--overlays', '0'],
                   cwd=ROOT, check=True)  # every class is scored at every site, also those its own site never labelled
    auto = json.loads((tmp_path / 'runs' / 'partial_federated' / 'eval_test' / 'summary.json').read_text())['modes']
    assert set(auto) == {'auto', 'oracle'} and auto['auto']['volumes'] == 1  # automatic: no reference box was used
    own = tmp_path / 'runs' / 'partial_federated' / 'eval_own'  # S-B: a scan's reference holds only its site's labels
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(tmp_path / 'runs' / 'partial_federated'), '--split', 'test',
                    '--prompts', 'auto', '--max-volumes', '2', '--save-nifti', '0', '--overlays', '0', '--out', str(own),
                    '--set', 'federated.score_site_labels=true'], cwd=ROOT, check=True)
    with open(own / 'metrics_volume.csv') as f:
        rows = list(csv.DictReader(f))
    labelled = {'A': {'liver', 'aorta'}, 'B': {'spleen', 'aorta'}}
    assert rows and {r['site'] for r in rows} == {'A', 'B'}
    assert all(r['structure'] in labelled[r['site']] or int(r['pred_voxels']) == 0 for r in rows)  # others: not scored
    real = tmp_path / 'eval_real'  # S-B P2: scored on the datasets' real labels, not the (smaller) training label sets
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(tmp_path / 'runs' / 'partial_federated'), '--split', 'test',
                    '--prompts', 'auto', '--skip-volumes', '1', '--save-nifti', '0', '--overlays', '0', '--out', str(real),
                    '--set', 'federated.score_site_labels=true',
                    'federated.score_label_sets={A: [liver, aorta, spleen], B: [spleen]}'], cwd=ROOT, check=True)
    with open(real / 'metrics_volume.csv') as f:
        rows2 = list(csv.DictReader(f))
    labelled = {'A': {'liver', 'aorta', 'spleen'}, 'B': {'spleen'}}
    assert rows2 and all(r['structure'] in labelled[r['site']] or int(r['pred_voxels']) == 0 for r in rows2)
    with open(tmp_path / 'runs' / 'partial_federated' / 'eval_test' / 'metrics_volume.csv') as f:
        first = {r['subject'] for r in csv.DictReader(f)}  # the scan --max-volumes 1 scored
    skipped = {r['subject'] for r in rows2}  # --skip-volumes 1: every other test scan
    assert len(first) == 1 and not first & skipped and {r['subject'] for r in rows} <= first | skipped
    run = tmp_path / 'runs' / 'presence'  # presence + coarse-mask head with distillation (pilots6 recipe)
    subprocess.run([sys.executable, 'train.py', '--out', str(run), '--mode', 'federated', *partial, 'model.presence=true',
                    'model.locate=true', 'model.presence_queries=true', 'train.head_lr_mult=3'], cwd=ROOT, check=True)
    log = [json.loads(x) for x in (run / 'log.jsonl').read_text().splitlines()]
    assert any('presence_bce' in r and 'locate' in r for r in log)
    assert 'presence_head.query' in torch.load(run / 'best.pt', map_location='cpu')  # the head's own class queries
    for extra in (['prompt.presence_smooth_mm=10'], ['prompt.auto_3d=true']):
        subprocess.run([sys.executable, 'evaluate.py', '--run', str(run), '--split', 'test', '--prompts', 'auto',
                        '--max-volumes', '1', '--save-nifti', '0', '--overlays', '0', '--set',
                        'prompt.presence_threshold=0.3', *extra], cwd=ROOT, check=True)
    dx = tmp_path / 'dx'  # automatic-mode diagnostics: auto_PB = the oracle prompts + auto's largest-component step
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(run), '--split', 'test', '--prompts', 'auto', 'auto_P',
                    'auto_B', 'auto_PB', 'oracle', '--max-volumes', '1', '--save-nifti', '1', '--overlays', '0', '--out',
                    str(dx), '--set', 'prompt.presence_threshold=0.3'], cwd=ROOT, check=True)
    assert set(json.loads((dx / 'summary.json').read_text())['modes']) == {'auto', 'auto_P', 'auto_B', 'auto_PB', 'oracle'}
    read = lambda m: sitk.GetArrayFromImage(sitk.ReadImage(str(next((dx / 'nifti').glob(f'*_{m}.nii.gz')))))  # noqa: E731
    import evaluate
    assert np.array_equal(read('auto_PB'), evaluate.largest_components(read('oracle')))
    box = tmp_path / 'box'  # pred3d: boxes from a 3D model's label map; the reference as that map gives the oracle prompts
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(run), '--split', 'test', '--prompts', 'oracle', 'pred3d',
                    '--box-dir', str(prep / 'labels'), '--max-volumes', '1', '--save-nifti', '1', '--overlays', '0',
                    '--out', str(box), '--set', 'prompt.expand_px=0'], cwd=ROOT, check=True)
    read = lambda m: sitk.GetArrayFromImage(sitk.ReadImage(str(next((box / 'nifti').glob(f'*_{m}.nii.gz')))))  # noqa: E731
    assert read('oracle').any() and np.array_equal(read('pred3d'), read('oracle'))
    sw = tmp_path / 'sweep'  # revision: threshold sweep + hybrid (no rib or vertebra here: hybrid = auto), Dice only
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(run), '--split', 'test', '--prompts', 'auto', 'auto_t0.3',
                    'auto_t0.05_r0.3', 'hybrid', '--box-dir', str(prep / 'labels'), '--dice-only', '--max-volumes', '1',
                    '--save-nifti', '1', '--overlays', '0', '--out', str(sw), '--set', 'prompt.presence_threshold=0.3'],
                   cwd=ROOT, check=True)
    modes = json.loads((sw / 'summary.json').read_text())['modes']
    assert set(modes) == {'auto', 'auto_t0.3', 'auto_t0.05_r0.3', 'hybrid'} and np.isnan(modes['auto']['nsd_subject_mean'])
    read = lambda m: sitk.GetArrayFromImage(sitk.ReadImage(str(sw / 'nifti' / next(  # noqa: E731
        f.name for f in (sw / 'nifti').glob('*.nii.gz') if f.name.endswith(f'_{m}.nii.gz')))))
    assert (read('auto_t0.3') == read('auto')).mean() > 0.999 and (read('hybrid') == read('auto')).mean() > 0.999
    # personalised federated LoRA (FedSA-LoRA style: up-factors A stay at each site) and the naive baseline
    run = tmp_path / 'runs' / 'personal'
    subprocess.run([sys.executable, 'train.py', '--out', str(run), '--mode', 'federated', *common, 'federated.mu=0',
                    'federated.local=["*.A"]', 'federated.sor=1e-4'], cwd=ROOT, check=True)  # + IAT's regulariser
    assert json.loads((run / 'sites.json').read_text())['personal'] and (run / 'sites' / 'A.pt').exists()
    assert not torch.equal(*[torch.load(run / 'sites' / f'{c}.pt', map_location='cpu')['vision_encoder.layers.0.attn.qkv.lora_q.A']
                             for c in 'AB'])  # each site its own A
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(run), '--split', 'test', '--prompts', 'oracle',
                    '--max-volumes', '2', '--save-nifti', '0', '--overlays', '0'], cwd=ROOT, check=True)
    run = tmp_path / 'runs' / 'naive'
    subprocess.run([sys.executable, 'train.py', '--out', str(run), '--mode', 'federated', *partial,
                    'federated.aggregate=fedavg', 'federated.reweight=false', 'federated.distill=0',
                    'prompt.absent_per_slice=1'], cwd=ROOT, check=True)
    assert json.loads((run / 'summary.json').read_text())['steps'] >= 1
    assert subprocess.run([sys.executable, 'evaluate.py', '--run', str(tmp_path / 'runs' / 'central'), '--split', 'test',
                           '--prompts', 'auto', '--max-volumes', '1', '--save-nifti', '0', '--overlays', '0'],
                          cwd=ROOT).returncode != 0  # no class tokens: no automatic mode
    # pause at the deadline, then resume from state.pt with the same --out
    run = tmp_path / 'runs' / 'paused'
    subprocess.run([sys.executable, 'train.py', '--out', str(run), *common, 'train.max_steps=4', 'train.max_hours=1e-9'],
                   cwd=ROOT, check=True)
    assert (run / 'state.pt').exists() and not (run / 'summary.json').exists()
    subprocess.run([sys.executable, 'train.py', '--out', str(run), *common, 'train.max_steps=4'], cwd=ROOT, check=True)
    resumed = json.loads((run / 'summary.json').read_text())
    assert resumed['steps'] == 4 and resumed['resumes'] == 1
    local = tmp_path / 'runs' / 'local'  # per-site models on a site-balanced subset: both test sites must appear
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(local), '--split', 'test', '--prompts', 'oracle',
                    '--max-volumes', '2', '--save-nifti', '0', '--overlays', '0'], cwd=ROOT, check=True)
    with open(local / 'eval_test' / 'metrics_volume.csv') as f:
        assert {r['site'] for r in csv.DictReader(f)} == {'A', 'B'}
    run = tmp_path / 'runs' / 'central'
    subprocess.run([sys.executable, 'evaluate.py', '--run', str(run), '--split', 'test', '--prompts', 'oracle', 'shift20',
                    'box3d', '--max-volumes', '1', '--save-nifti', '1', '--overlays', '1'], cwd=ROOT, check=True)
    summary = json.loads((run / 'eval_test' / 'summary.json').read_text())['modes']
    assert set(summary) == {'oracle', 'shift20', 'box3d'}
    assert all(0 <= s['dice_pairs'] <= 1 and s['volumes'] == 1 for s in summary.values())
    with open(tmp_path / 'runs' / 'results.csv') as f:
        modes = [(r['run'], r['mode']) for r in csv.DictReader(f)]
    assert [m for r, m in modes if r == 'central'] == ['oracle', 'shift20', 'box3d'] and ('local', 'oracle') in modes
    assert ('partial_federated', 'auto') in modes and ('personal', 'oracle') in modes  # one row per run and mode
    # an automatic method's label maps are scored with the same metrics: the references themselves score 1
    preds = tmp_path / 'preds'
    preds.mkdir()
    for sid in json.loads((prep / 'splits.json').read_text())['splits']['test']:
        shutil.copy(prep / 'labels' / f'{sid}.nii.gz', preds / f'{sid}.nii.gz')
    subprocess.run([sys.executable, 'evaluate.py', '--pred-dir', str(preds), '--pred-name', 'reference', '--out',
                    str(tmp_path / 'ref_eval'), '--save-nifti', '0', '--overlays', '0', '--set',
                    f'data.root={root.as_posix()}', f'data.prepared={prep.as_posix()}'], cwd=ROOT, check=True)
    ref = json.loads((tmp_path / 'ref_eval' / 'summary.json').read_text())['modes']['reference']
    assert ref['dice_pairs'] == 1 and ref['nsd_pairs'] == 1 and ref['dice_volume_macro'] == 1
    # user-box inference: a world-coordinate box around s0005's liver must yield liver labels only
    ct = sitk.ReadImage(str(root / 's0005' / 'ct.nii.gz'))
    p0, p1 = ct.TransformIndexToPhysicalPoint((10, 8, 1)), ct.TransformIndexToPhysicalPoint((21, 19, 4))
    (tmp_path / 'boxes.json').write_text(json.dumps({'liver': [*p0, *p1]}))
    out = tmp_path / 'pred.nii.gz'
    subprocess.run([sys.executable, 'predict.py', '--run', str(run), '--ct', str(root / 's0005' / 'ct.nii.gz'),
                    '--boxes', str(tmp_path / 'boxes.json'), '--out', str(out)], cwd=ROOT, check=True)
    assert set(np.unique(sitk.GetArrayFromImage(sitk.ReadImage(str(out))))) <= {0, 2}
