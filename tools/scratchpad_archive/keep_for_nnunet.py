"""Keep the given accounts' quota for nnU-Net until Kaggle's weekly reset, release their hold, and show every account.
Run from C:\\RR AA while no scheduler runs: python keep_for_nnunet.py user ..."""
import calendar, sys, time
sys.path.insert(0, r'C:\RR AA')
import kaggle_notebook as k

st = k.load_state()
until = calendar.timegm((2026, 11, 14, 0, 0, 0))  # Saturday 00:00 UTC
for u in sys.argv[1:]:
    st['accounts'][u].update(cooldown=0, nnunet_only_until=until)
k.save_state(st)
t = lambda s: time.strftime('%m-%d %H:%M', time.localtime(s)) if s > time.time() else '-'
for u, a in st['accounts'].items():
    print(f"{u:22s} running={(a.get('running') or {}).get('kernel')} cooldown={t(a['cooldown'])} "
          f"nnunet_only_until={t(a.get('nnunet_only_until', 0))} nnunet_ready={a.get('nnunet_ready')}")
