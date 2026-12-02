"""Clear the scheduler's hold (cooldown) on the given accounts while the running scheduler sleeps between passes: it saves
scheduler.json after every step, so an edit made during a pass would be overwritten. Run from C:\\RR AA: python release.py user ..."""
import sys, time
sys.path.insert(0, r'C:\RR AA')
import kaggle_notebook as k

while True:
    age = time.time() - k.STATE.stat().st_mtime
    if 30 <= age <= 240:  # the pass ended at least 30 s ago and the next one is minutes away
        break
    time.sleep(10)
st = k.load_state()
for u in sys.argv[1:]:
    st['accounts'][u]['cooldown'] = 0
k.save_state(st)
print(time.strftime('%H:%M:%S'), 'released', sys.argv[1:], flush=True)
