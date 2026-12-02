import os, subprocess, sys
sys.path.insert(0, '.')
import kaggle_notebook as K
user, slug = sys.argv[1:3]
cmd = ("cd /tmp && git clone --depth 1 https://github.com/neheller/kits23 && cd kits23 && pip install -q -e . && "
       "kits23_download_data && du -sh dataset && ls dataset | head -3 && ls dataset | wc -l && "
       "n=$(du -s --block-size=1G dataset | cut -f1); if [ \"$n\" -le 19 ]; then mkdir -p /kaggle/working/kits23 && "
       "cp -r dataset /kaggle/working/kits23/ && cp LICENSE* README* /kaggle/working/kits23/ 2>/dev/null; "
       "else echo \"too large for the 20 GB output: $n GB\"; fi; du -sh /kaggle/working")
env = {**os.environ, 'KAGGLE_API_TOKEN': K.accounts()[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
subprocess.run([sys.executable, 'kaggle_run.py', 'push', slug, '--cpu', '--no-data', '--', 'bash', '-c', cmd], env=env, check=True)
