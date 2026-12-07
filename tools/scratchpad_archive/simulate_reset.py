"""Dry run of the scheduler's first pass after the weekly reset: every account idle with 30 h, holds expired.
Uses only scheduler.json and local status files; no tokens, no Kaggle calls. Run from C:\RR AA."""
import copy, json, sys, time, calendar
sys.path.insert(0, '.')
import kaggle_notebook as k

st = copy.deepcopy(k.load_state())
reset = calendar.timegm((2026, 11, 14, 0, 5, 0))  # 06:05 Dhaka
users = list(st['accounts'])
print('active runs by account:')
by = {}
for e, x in st['exps'].items():
    if x['status'] == 'active':
        by.setdefault(x.get('kernel_user') or x['account'], []).append(e)
for u in users:
    print(f'  {u:24s} {by.get(u, [])}')
for u in users:
    a = st['accounts'][u]
    a.update(running=None, cooldown=0, kaggle_left=30.0)
print('\nfirst pass after the reset:')
for u in users:
    h = k.session_hours(st['accounts'][u], reset)
    got = k.pick(st, u, None, h, now=reset, users=users)
    print(f'  {u:24s} {h:4.1f} h -> {got}')
    if got:
        st['accounts'][u]['running'] = dict(kernel='sim', exps=list(got), pushed=reset, hours=h)
        for e in got:
            st['exps'][e].update(account=u, status='active')
idle = [u for u in users if not st['accounts'][u]['running']]
waiting = [e for e, x in st['exps'].items() if x['status'] == 'active' and not any(e in (a['running'] or {}).get('exps', []) for a in st['accounts'].values())]
print('\nidle accounts:', idle)
print('runs left waiting:', waiting)
