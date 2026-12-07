"""Run ONLY while the scheduler is stopped (safe-edit procedure): load the state with the new code (adds the S-B P2 runs,
held), release them, and keep the scheduler off the three S-B hosts that run revision plan A and C until Mon 30 Nov 12:00.
Usage (repo dir): python restart_edit.py"""
import sys
import time

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

st = K.load_state()
p2 = [e for e in st['exps'] if '_p2_s' in e and e.startswith('SB_')]
for e in p2:
    st['exps'][e]['hold'] = False
until = time.mktime(time.strptime('2026-11-30 12:00', '%Y-%m-%d %H:%M'))
for u in ('redoyahmmed', 'mdfuadurrahmansojib', 'rafidasharminlubna'):
    st['accounts'][u]['cooldown'] = until
K.save_state(st)
print('released', sorted(p2), '| A/C hosts off until', time.strftime('%a %d %b %H:%M', time.localtime(until)))
print({e: (st['exps'][e]['status'], st['exps'][e].get('hold')) for e in p2})
