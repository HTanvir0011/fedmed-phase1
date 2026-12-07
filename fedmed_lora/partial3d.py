"""Partial-label losses and FedAvg for the federated 3D baselines (nnU-Net, nnunet_prepare.py's nnUNetTrainer_FedPartial).
Plain torch, so the tests need no nnU-Net.

Marginal loss (Shi et al., Medical Image Analysis 2021): a site that annotates the foreground classes A sees every
other class as background, so the network's probabilities of the background and of the classes outside A are summed
into one class "background or not annotated here" before nnU-Net's Dice + CE, and the site's target maps the classes
outside A to it. ConDistFL (Wang et al., 2023): marginal loss plus, on the voxels the site labels as that merged
background, the KL divergence of the student's distribution over {background} + the site's unannotated classes from
the round's global model's (both renormalised over those classes), so the global model's knowledge of the classes the
site cannot label is kept, conditioned on the voxel not being one of the site's own structures."""
import torch
import torch.nn.functional as F


def marginal_logits(logits, keep):
    """(B, C, ...) logits -> (B, 1 + len(keep), ...): log-sum-exp over the background and the classes not in `keep`
    (the annotated foreground ids, a LongTensor), then the annotated classes. Its softmax = the merged probabilities."""
    drop = torch.ones(logits.shape[1], dtype=torch.bool, device=logits.device)
    drop[keep] = False
    return torch.cat([torch.logsumexp(logits[:, drop], 1, keepdim=True), logits[:, keep]], 1)


def lookup(keep, num_classes, device=None):
    """Class id -> channel of marginal_logits (classes outside `keep` -> 0, the merged background)."""
    lut = torch.zeros(num_classes, dtype=torch.long, device=device)
    lut[keep] = torch.arange(1, len(keep) + 1, device=device)
    return lut


def condist_kl(student, teacher, background, cond, max_voxels=1 << 18, generator=None):
    """ConDistFL's term: mean over the `background` voxels (B, 1, ... bool) of KL(teacher || student) over the classes
    `cond` (background + this site's unannotated classes), each distribution renormalised over them. teacher: logits over
    every class, or over `cond` only. Each sample contributes at most max_voxels of its background voxels, drawn
    uniformly: an unbiased estimate of the mean that keeps a 3D patch's 118-class terms within a 16-GB GPU."""
    t_all = teacher if teacher.shape[1] == len(cond) else teacher[:, cond]
    total, n = student.new_zeros((), dtype=torch.float32), 0
    for i in range(len(student)):
        idx = background[i].flatten().nonzero().flatten()
        if len(idx) > max_voxels:
            idx = idx[torch.randperm(len(idx), device=idx.device, generator=generator)[:max_voxels]]
        if not len(idx):
            continue
        s = F.log_softmax(student[i, cond].flatten(1)[:, idx].float(), 0)
        t = F.log_softmax(t_all[i].flatten(1)[:, idx].float(), 0)
        total, n = total + (t.exp() * (t - s)).sum(), n + len(idx)
    return total / max(n, 1)


class Averager:
    """Running sample-weighted average of state dicts (FedAvg): floating-point tensors are averaged, the others (counters)
    are taken from the first state. Holds one float32 sum, not every site's copy, on the CPU (GPU memory is the limit)."""

    def __init__(self):
        self.sum, self.w, self.first = None, 0.0, None

    def add(self, state, weight):
        if self.sum is None:
            self.first = {k: v.detach().cpu().clone() for k, v in state.items() if not v.is_floating_point()}
            self.sum = {k: torch.zeros(v.shape, dtype=torch.float32) for k, v in state.items() if v.is_floating_point()}
            self.dtype = {k: v.dtype for k, v in state.items()}
        for k in self.sum:
            self.sum[k] += float(weight) * state[k].detach().float().cpu()
        self.w += float(weight)

    def result(self):
        return {k: (self.sum[k] / self.w).to(self.dtype[k]) if k in self.sum else self.first[k] for k in self.dtype}
