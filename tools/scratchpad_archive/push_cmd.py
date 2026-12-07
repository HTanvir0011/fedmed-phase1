"""Push a CPU Kaggle kernel running the repo's code with the given command, as one account (token from
FEDMED_ACCOUNTS_FILE, never printed). Usage (repo dir): python push_cmd.py <account> <kernel slug> -- <command ...>"""
import os
import subprocess
import sys

sys.path.insert(0, '.')
import kaggle_notebook as K  # noqa: E402

user, slug, cmd = sys.argv[1], sys.argv[2], sys.argv[sys.argv.index('--') + 1:]
env = {**os.environ, 'KAGGLE_API_TOKEN': K.accounts()[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
subprocess.run([sys.executable, 'kaggle_run.py', 'push', slug, '--cpu', '--no-data', '--', *cmd], env=env, check=True)
