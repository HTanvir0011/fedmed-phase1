"""Kaggle GPU session hours used by the project, read-only. Scheduler sessions: push line to the first end line of the
same account/kernel in results/phase1/scheduler.log (capped at Kaggle's 12 h limit). Side kernels: the last timestamp
in their saved Kaggle session logs. Usage (repo dir): python gpu_used.py <scratchpad>"""
import glob
import json
import re
import sys
from collections import defaultdict
from datetime import datetime

PUSH = re.compile(r'^(\d\d-\d\d \d\d:\d\d) (\S+) (fedmed-\S+) \[.*successfully pushed')
END = re.compile(r'^(\d\d-\d\d \d\d:\d\d) (\S+) (fedmed-\S+) (COMPLETE|ERROR|CANCEL\w*) ')
t = lambda s: datetime.strptime('2026-' + s, '%Y-%m-%d %H:%M')  # noqa: E731
assert PUSH.match("11-07 15:41 a fedmed-s001 ['E3'] Kernel version 1 successfully pushed.  x")
assert END.match('11-08 03:18 a fedmed-s001 COMPLETE E3_dual_s0 active')

open_, sched, by_week = {}, [], defaultdict(float)
for line in open('results/phase1/scheduler.log', encoding='utf-8', errors='replace'):
    if m := PUSH.match(line):
        open_[m[2], m[3]] = t(m[1])
    elif (m := END.match(line)) and (m[2], m[3]) in open_:
        a = open_.pop((m[2], m[3]))
        h = min((t(m[1]) - a).total_seconds() / 3600, 12.0)
        sched.append(h)
        by_week[a.strftime('%m-%d')[:5]] += h
side = {}
for f in glob.glob(sys.argv[1] + '/**/fedmed-*.log', recursive=True):
    times = [e['time'] for e in json.loads(open(f, encoding='utf-8', errors='replace').read() or '[]') if 'time' in e]
    if times:
        side[f.replace('\\', '/').split('/')[-1][:-4]] = max(times) / 3600
print(f'scheduler sessions: {len(sched)}, {sum(sched):.1f} h; still open (no end line): {len(open_)}')
print(f'side kernels with logs: {len(side)}, {sum(side.values()):.1f} h')
for k, v in sorted(side.items()):
    print(f'  {k:22s} {v:5.1f} h')
