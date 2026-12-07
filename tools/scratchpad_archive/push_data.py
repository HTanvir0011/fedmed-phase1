"""Push one S-B package kernel (data attached: the account's fedmed-prepared gives classes.json). Token from
FEDMED_ACCOUNTS_FILE, never printed. Usage (repo dir): python push_data.py <account> <dataset>"""
import os, subprocess, sys
sys.path.insert(0, '.')
import kaggle_notebook as K
user, ds = sys.argv[1:3]
run = f"python fetch_sb.py {ds} --classes {{PREPARED}}/classes.json --out /kaggle/working/sb"
cmd = {'pediatric': "pip install -q 'pydicom<3' dcmrtstruct2nii && " + run.replace('pediatric', 'pediatric --workers 4', 1)}.get(ds, run)
env = {**os.environ, 'KAGGLE_API_TOKEN': K.accounts()[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
slug = {'kits23': 'fedmed-sb-kits23', 'amos': 'fedmed-sb-amos', 'pediatric': 'fedmed-sb-ped'}[ds]
subprocess.run([sys.executable, 'kaggle_run.py', 'push', slug, '--cpu', '--', 'bash', '-c', cmd], env=env, check=True)
