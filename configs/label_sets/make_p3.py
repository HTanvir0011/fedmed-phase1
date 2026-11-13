"""Scenario S-A, protocol P3 (overlap sweep): each site annotates its P2 groups plus a share rho of the other
structures, drawn with a fixed seed. Writes sa_p3_rho<percent>.yaml next to this file; rho = 0 is P2 and rho = 1 is
full labels (the Phase 1 S1 setting). Run from the repository root: python configs/label_sets/make_p3.py"""
import fnmatch
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).parent
names = [n for n, i in sorted(json.loads(Path('data/prepared/classes.json').read_text()).items(), key=lambda kv: kv[1]) if i]
groups = yaml.safe_load((HERE / 'groups.yaml').read_text())
p2 = yaml.safe_load((HERE / 'sa_p2.yaml').read_text())['sites']
own = {s: sorted(n for n in names if any(fnmatch.fnmatchcase(n, p) for g in gs for p in groups[g[1:]])) for s, gs in p2.items()}
for rho in (0.25, 0.5):
    rng = np.random.default_rng(0)
    sites = {}
    for s in sorted(own):
        rest = [n for n in names if n not in own[s]]
        sites[s] = own[s] + sorted(rng.choice(rest, round(rho * len(rest)), replace=False).tolist())
    head = f'# Scenario S-A, protocol P3, rho = {rho}: P2 plus {rho:.0%} of the other structures per site (seed 0; make_p3.py)\n'
    (HERE / f'sa_p3_rho{round(rho * 100)}.yaml').write_text(head + yaml.safe_dump({'sites': sites}, width=120))
    print(rho, {s: len(v) for s, v in sites.items()})
