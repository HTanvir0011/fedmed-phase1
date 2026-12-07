"""Run ONLY while the scheduler is stopped (safe-edit procedure): load the state with the new code, which adds the
aggregation-agent runs (SA_fedclasp_agent_s*, SB_fedclasp_agent_s*; S-B runs enter held), and release them.
Usage (repo dir): python tools/release_agent_runs.py"""
import sys

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

st = K.load_state()
new = sorted(e for e in st['exps'] if '_fedclasp_agent_s' in e)
assert len(new) == 6, new
for e in new:
    st['exps'][e]['hold'] = False
K.save_state(st)
print({e: (st['exps'][e]['status'], st['exps'][e].get('hold')) for e in new})
