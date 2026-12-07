"""Push a CPU Kaggle kernel that downloads one file straight to Kaggle's disk (server to server; nothing touches this PC),
checks its MD5 and keeps it as the kernel's output. The token comes from FEDMED_ACCOUNTS_FILE and is never printed.
Usage (repo dir, FEDMED_ACCOUNTS_FILE set): python push_sb.py <account> <kernel slug> <url> <md5> <file name>"""
import os
import subprocess
import sys

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

user, slug, url, md5, name = sys.argv[1:6]
token = K.accounts()[user]
cmd = (f"mkdir -p /kaggle/working/sb && df -h /kaggle/working /tmp | tail -2 && "
       f"curl -fL --retry 10 --retry-delay 30 --retry-all-errors -C - -o /kaggle/working/sb/{name} '{url}' && "
       f"ls -l /kaggle/working/sb && echo '{md5}  /kaggle/working/sb/{name}' | md5sum -c -")
env = {**os.environ, 'KAGGLE_API_TOKEN': token, 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
subprocess.run([sys.executable, 'kaggle_run.py', 'push', slug, '--cpu', '--no-data', '--', 'bash', '-c', cmd],
               env=env, check=True)
