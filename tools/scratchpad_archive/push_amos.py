import os, subprocess, sys
sys.path.insert(0, '.')
import kaggle_notebook as K
user, slug = sys.argv[1:3]
url, md5 = 'https://zenodo.org/api/records/7155725/files/amos22.zip/content', '67717b2a483ac0744c89c3016b7aaef7'
cmd = (f"mkdir -p /tmp/amos /kaggle/working/amos && curl -fL --retry 10 --retry-delay 30 --retry-all-errors -C - -o /tmp/amos/amos22.zip '{url}' && "
       f"ls -l /tmp/amos && echo '{md5}  /tmp/amos/amos22.zip' | md5sum -c - && cd /tmp/amos && unzip -q amos22.zip && "
       "find /tmp/amos -maxdepth 3 -type d | head -20 && du -sh /tmp/amos/*/* | head -20 && "
       "for d in imagesTr labelsTr imagesVa labelsVa; do cp -r /tmp/amos/amos22/$d /kaggle/working/amos/ 2>/dev/null; done; "
       "cp /tmp/amos/amos22/*.json /kaggle/working/amos/ 2>/dev/null; du -sh /kaggle/working/amos; ls /kaggle/working/amos")
env = {**os.environ, 'KAGGLE_API_TOKEN': K.accounts()[user], 'KAGGLE_USER': user, 'PYTHONUTF8': '1', 'MSYS_NO_PATHCONV': '1'}
subprocess.run([sys.executable, 'kaggle_run.py', 'push', slug, '--cpu', '--no-data', '--', 'bash', '-c', cmd], env=env, check=True)
