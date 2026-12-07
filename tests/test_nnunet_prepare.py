"""nnunet_prepare.py: oversized test CTs are predicted in overlapping parts and joined back exactly."""
import numpy as np
import SimpleITK as sitk

import nnunet_prepare as N


def test_pieces_cover_the_axis_once_within_budget():
    for n, other, vmax, m in [(603, 333 * 333, 20_000_000, 64), (467, 467 * 166, 20_000_000, 64), (90, 1200, 48000, 8)]:
        ps = N.pieces(n, other, vmax, m)
        assert [p[2] for p in ps] == [0] + [p[3] for p in ps[:-1]] and ps[-1][3] == n  # shares tile [0, n) in order
        assert all((b - a) * other <= vmax and a == max(0, f - m) and b == min(n, t + m) for a, b, f, t in ps)
    assert N.pieces(40, 1200, 48000, 8) == [(0, 40, 0, 40)]


def test_until_retried_restarts_a_failed_command_but_not_at_the_deadline(tmp_path, monkeypatch):
    import sys
    import time
    import pytest
    monkeypatch.setattr(N.time, 'sleep', lambda s: None)
    flag = tmp_path / 'ran'  # fails on the first start only, as a prediction the OOM killer took
    once = f"import pathlib, sys; f = pathlib.Path(r'{flag}'); first = not f.exists(); f.touch(); sys.exit(int(first))"
    N.until_retried([sys.executable, '-c', once], None, None)
    with pytest.raises(SystemExit, match=r'exited with \[1\]'):  # always failing: gives up after `tries`
        N.until_retried([sys.executable, '-c', 'import sys; sys.exit(1)'], None, None, tries=2)
    with pytest.raises(SystemExit) as e:  # the deadline: stopped once, not started again
        N.until_retried([sys.executable, '-c', 'import time; time.sleep(60)'], None, time.time() - 1)
    assert e.value.code == 3


def write(path, arr, origin=(10.0, -20.0, 30.0)):
    img = sitk.GetImageFromArray(arr)  # arr is (z, y, x)
    img.SetSpacing((1.5, 1.5, 1.5))
    img.SetOrigin(origin)
    sitk.WriteImage(img, str(path))
    return img


def test_split_and_stitch_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    images, whole, parts, out = (tmp_path / d for d in ('imagesTs', 'whole', 'parts', 'out'))
    for d in (images, whole, parts, out / 'parts'):
        d.mkdir(parents=True)
    tall = rng.integers(0, 118, (90, 30, 40), dtype=np.uint8)  # longest along z (ITK axis 2)
    wide = rng.integers(0, 118, (20, 30, 100), dtype=np.uint8)  # longest along x (ITK axis 0)
    ref = {'s0001': write(images / 's0001_0000.nii.gz', tall), 's0003': write(images / 's0003_0000.nii.gz', wide)}
    write(images / 's0002_0000.nii.gz', tall[:20])  # fits: predicted whole
    write(images / 's0004_0000.nii.gz', tall)
    (out / 's0004.nii.gz').write_bytes(b'finished')  # finished earlier: left alone
    plan = N.split_inputs(images, whole, parts, out, max_voxels=48000, margin=8)
    assert [p.name for p in whole.iterdir()] == ['s0002_0000.nii.gz'] and sorted(plan) == ['s0001', 's0003']
    assert plan['s0001'][0] == 2 and plan['s0003'][0] == 0 and len(plan['s0001'][1]) == 4
    for sid, (axis, ps) in plan.items():  # stand-in for nnU-Net: the part itself, with 255 in the margins it must not supply
        for k, (start, stop, a, b) in enumerate(ps):
            arr = sitk.GetArrayFromImage(sitk.ReadImage(str(parts / f'{sid}_p{k:02d}_0000.nii.gz')))
            keep = np.zeros(stop - start, bool)
            keep[a - start:b - start] = True
            shape = [1, 1, 1]
            shape[2 - axis] = stop - start
            write(out / 'parts' / f'{sid}_p{k:02d}.nii.gz', np.where(keep.reshape(shape), arr, 255).astype(np.uint8))
    N.stitch(plan, images, out)
    for sid, arr in (('s0001', tall), ('s0003', wide)):
        res = sitk.ReadImage(str(out / f'{sid}.nii.gz'))
        assert np.array_equal(sitk.GetArrayFromImage(res), arr) and res.GetOrigin() == ref[sid].GetOrigin()
    assert not list((out / 'parts').iterdir())
