"""Config loading (YAML files + dotted overrides), AMP selection, environment capture, JSONL logging."""
import json
import platform
import sys
from pathlib import Path

import torch
import yaml


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_config(paths, overrides=()):
    """Later files override earlier ones; then `section.key=value` overrides (values parsed as YAML)."""
    cfg = {}
    for p in paths:
        _merge(cfg, yaml.safe_load(Path(p).read_text(encoding='utf-8')))
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg, overrides):
    for o in overrides:
        key, sep, val = o.partition('=')
        if not sep:
            raise ValueError(f'override must look like section.key=value, got {o!r}')
        *parents, leaf = key.split('.')
        node = cfg
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def amp_dtype(setting):
    """'auto': bf16 on Ampere or newer, fp16 (with loss scaling) on older GPUs such as Kaggle's T4/P100, None on CPU."""
    if setting == 'none' or not torch.cuda.is_available():
        return None
    if setting == 'auto':
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return {'bf16': torch.bfloat16, 'fp16': torch.float16}[setting]


def env_info():
    import numpy
    import scipy
    import SimpleITK
    import transformers
    info = dict(python=sys.version.split()[0], platform=platform.platform(), torch=torch.__version__,
                cuda=torch.version.cuda, transformers=transformers.__version__,
                simpleitk=SimpleITK.Version_VersionString(), numpy=numpy.__version__, scipy=scipy.__version__)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
    return info


class JsonlLog:
    def __init__(self, path):
        self.f = open(path, 'a', encoding='utf-8')

    def __call__(self, **rec):
        self.f.write(json.dumps(rec, default=float) + '\n')
        self.f.flush()
