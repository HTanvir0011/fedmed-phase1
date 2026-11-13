"""Copy part of the TotalSegmentator v3 CT volumes out of the remote zip with HTTP range requests (no full download).

    python kaggle_run.py push fedmed-ct-0 --cpu --no-data -- python fetch_ct.py --part 0 --parts 4 --out /kaggle/working/ct

Kaggle never finished processing the 37 GB zip as a dataset, so four CPU kernels each save a quarter of the CTs as
their output, and kaggle_run.py attaches those outputs to every training kernel. The masks are not fetched:
prepare_data.py already merged them into the fedmed-prepared dataset. zipfile checks each member's CRC while reading.
"""
import argparse
import shutil
import time
from pathlib import Path

from remotezip import RemoteIOError, RemoteZip

URL = ('https://www.dropbox.com/scl/fi/vdk8n2yzdj3tuqvt4k0c2/Totalsegmentator_dataset_v300.zip'
       '?rlkey=cd05lnz5bxw0wm1ecd9eljhx6&dl=1')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', type=int, required=True)
    ap.add_argument('--parts', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default=URL)
    a = ap.parse_args()
    t0, done = time.time(), 0
    with RemoteZip(a.url) as z:
        cts = sorted(n for n in z.namelist() if n.endswith('/ct.nii.gz'))
        mine = cts[a.part::a.parts]
        print(f'{len(cts)} CTs in the zip; part {a.part}/{a.parts} copies {len(mine)}', flush=True)
        for k, name in enumerate(mine, 1):
            dst = Path(a.out) / Path(name).parent.name / 'ct.nii.gz'
            size = z.getinfo(name).file_size
            if not (dst.exists() and dst.stat().st_size == size):
                dst.parent.mkdir(parents=True, exist_ok=True)
                for attempt in range(1, 9):  # the mirror answers 500 now and then, most often to many parallel readers
                    try:
                        with z.open(name) as src, open(dst, 'wb') as fh:
                            shutil.copyfileobj(src, fh, 1 << 22)
                        break
                    except RemoteIOError as err:
                        if attempt == 8:
                            raise
                        print(f'{name}: {err}; retry {attempt} in {30 * attempt} s', flush=True)
                        time.sleep(30 * attempt)
            done += size
            if k % 25 == 0 or k == len(mine):
                print(f'{k}/{len(mine)} {done / 1e9:.1f} GB {done / 1e6 / (time.time() - t0):.0f} MB/s', flush=True)


if __name__ == '__main__':
    main()
