"""Print each status change of the scheduler's running sessions; stop when none is QUEUED (or after `hours`).
Run from C:\\RR AA with FEDMED_ACCOUNTS_FILE set: python watch_running.py [hours]"""
import sys, time
sys.path.insert(0, r'C:\RR AA')
import kaggle_notebook as k

end = time.time() + float(sys.argv[1] if len(sys.argv) > 1 else 1) * 3600
toks, last = k.accounts(), {}
while time.time() < end:
    now = {u: (a['running']['kernel'], k.status(toks[u], u, a['running']['kernel']))
           for u, a in k.load_state()['accounts'].items() if a.get('running')}
    for u, v in now.items():
        if last.get(u) != v:
            print(time.strftime('%H:%M'), u, *v, flush=True)
    last = now
    if not any(s == 'QUEUED' for _, s in now.values()):
        break
    time.sleep(120)
