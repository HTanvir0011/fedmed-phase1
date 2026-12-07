"""S-B data: 1.5 mm resampling, label mapping per configs/label_sets/sb_maps.yaml (sides, AMOS ids, Pediatric contour
names), the package index and the merge with TotalSegmentator that training reads."""
import csv
import json

import numpy as np
import pytest
import SimpleITK as sitk
import yaml

import fetch_sb
from fedmed_lora import data

NAMES = sorted({n.replace('<side>', s) for t in fetch_sb.MAPS.values() for n in t.values() if n for s in ('left', 'right')})


def volume(arr, spacing=(1.5, 1.5, 1.5)):
    img = sitk.GetImageFromArray(arr)  # arr is (z, y, x); spacing is (x, y, z); identity direction = LPS
    img.SetSpacing(spacing)
    img.SetOrigin((-10.0, 20.0, 5.0))
    return img


@pytest.fixture
def classes(tmp_path):
    p = tmp_path / 'classes.json'  # every class the maps name (ids in alphabetical order, as prepare_data.py numbers them)
    p.write_text(json.dumps({'background': 0, **{n: i for i, n in enumerate(NAMES, 1)}}))
    return p


def ids_of(classes):
    return json.loads(classes.read_text())


def test_resample_keeps_geometry_and_labels():
    ct = volume(np.full((20, 100, 100), 40, np.int16), (0.8, 0.8, 3.0))
    lab = np.zeros((20, 100, 100), np.uint8)
    lab[5:15, 20:60, 30:70], lab[8:12, 70:90, 10:30] = 1, 2
    out = fetch_sb.resample(ct)
    assert out.GetSpacing() == (1.5, 1.5, 1.5) and out.GetSize() == (54, 54, 40)  # ceil(100 * 0.8 / 1.5), ceil(20 * 3 / 1.5)
    assert out.GetOrigin() == ct.GetOrigin() and out.GetPixelID() == sitk.sitkInt16
    seg = fetch_sb.resample(volume(lab, (0.8, 0.8, 3.0)), label=True, ref=out)
    a = sitk.GetArrayFromImage(seg)
    assert seg.GetSize() == out.GetSize() and seg.GetPixelID() == sitk.sitkUInt8 and set(np.unique(a)) == {0, 1, 2}
    vol = lambda x, s: (x > 0).sum() * np.prod(s)  # the structure keeps its physical volume (within resampling error)
    assert abs(vol(a == 1, seg.GetSpacing()) / vol(lab == 1, (0.8, 0.8, 3.0)) - 1) < 0.15


def kidneys():
    """A body (x 10-89) with a kidney each side; a tumour on the patient's left kidney (high x in LPS), a cyst on the right."""
    ct = np.full((12, 60, 100), -1000, np.int16)
    ct[:, 10:50, 10:90] = 40
    lab = np.zeros(ct.shape, np.uint8)
    lab[3:9, 20:35, 65:80], lab[3:9, 20:35, 20:35] = 1, 1  # left kidney (x 65-79), right kidney (x 20-34)
    lab[5:7, 25:30, 80:84] = 2  # tumour touching the left kidney
    lab[4:6, 22:26, 15:20] = 3  # cyst touching the right kidney
    return ct, lab


def test_a_label_drawn_on_both_sides_is_split_by_body_side():
    ct, lab = kidneys()
    m = fetch_sb.sided(lab, ct, fetch_sb.MAPS['kits23'])
    assert m['kidney_left'].sum() == (lab[..., 50:] > 0).sum() - (lab == 3)[..., 50:].sum()  # kidney + its tumour
    assert m['kidney_right'].sum() == ((lab == 1) & (np.arange(100) < 50)).sum()
    assert m['kidney_cyst_right'].sum() == (lab == 3).sum() and m['kidney_cyst_left'].sum() == 0


def test_kits23_package_maps_and_splits_the_kidneys(tmp_path, classes):
    ct, lab = kidneys()
    case = tmp_path / 'src' / 'dataset' / 'case_00007'
    case.mkdir(parents=True)
    sitk.WriteImage(volume(ct), str(case / 'imaging.nii.gz'))
    sitk.WriteImage(volume(lab), str(case / 'segmentation.nii.gz'))
    fetch_sb.kits23(tmp_path / 'sb', classes, src=tmp_path / 'src')
    out = sitk.ReadImage(str(tmp_path / 'sb' / 'prepared' / 'labels' / 'kits23_case_00007.nii.gz'))
    c = ids_of(classes)
    a = sitk.GetArrayFromImage(out)
    assert set(np.unique(a)) == {0, c['kidney_left'], c['kidney_right'], c['kidney_cyst_right']}
    assert (a[..., 50:] == c['kidney_left']).sum() == (lab[..., 50:] > 0).sum()  # the tumour is part of its kidney
    ct_out = sitk.ReadImage(str(tmp_path / 'sb' / 'ct' / 'kits23_case_00007' / 'ct.nii.gz'))
    assert ct_out.GetSize() == out.GetSize() and ct_out.GetSpacing() == (1.5, 1.5, 1.5)
    with open(tmp_path / 'sb' / 'prepared' / 'subjects.csv') as fh:
        rows = list(csv.DictReader(fh))
    assert rows == [dict(id='kits23_case_00007', split='train', labelled_slices='6', meta_dataset='kits23')]


def amos_src(tmp, names):
    for d in ('imagesTr', 'labelsTr'):
        (tmp / d).mkdir(parents=True)
    (tmp / 'dataset.json').write_text(json.dumps({'labels': {'0': 'background', **{str(k): v for k, v in names.items()}}}))
    lab = np.zeros((6, 30, 30), np.uint8)
    lab[1:4, 5:10, 5:10], lab[1:4, 15:20, 15:20], lab[2:3, 20:25, 5:10] = 9, 15, 6  # postcava, prostate/uterus, liver
    for case in ('amos_0001', 'amos_0501'):  # 0501: an MRI scan, left out
        sitk.WriteImage(volume(np.full(lab.shape, 30, np.int16)), str(tmp / 'imagesTr' / f'{case}.nii.gz'))
        sitk.WriteImage(volume(lab), str(tmp / 'labelsTr' / f'{case}.nii.gz'))


def test_amos_package_maps_its_ids_and_leaves_out_mri(tmp_path, classes):
    amos_src(tmp_path / 'src', {k: v.title() for k, v in fetch_sb.AMOS_NAMES.items()})  # case does not matter
    fetch_sb.amos(tmp_path / 'sb', classes, src=tmp_path / 'src')
    labels = sorted(p.name for p in (tmp_path / 'sb' / 'prepared' / 'labels').iterdir())
    assert labels == ['amos_0001.nii.gz']  # no MRI
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / 'sb' / 'prepared' / 'labels' / labels[0])))
    c = ids_of(classes)
    assert set(np.unique(a)) == {0, c['inferior_vena_cava'], c['liver']}  # prostate/uterus: not annotated -> background


def test_amos_refuses_a_release_with_other_label_ids(tmp_path, classes):
    amos_src(tmp_path / 'src', {**fetch_sb.AMOS_NAMES, 9: 'inferior vena cava', 10: 'postcava'})
    with pytest.raises(SystemExit, match='AMOS labels differ'):
        fetch_sb.amos(tmp_path / 'sb', classes, src=tmp_path / 'src')


def test_pediatric_contours_map_by_name_and_unknown_ones_are_reported(tmp_path):
    ct = fetch_sb.resample(volume(np.zeros((8, 20, 20), np.int16)))
    for name, (z, y) in {'Large-Intestine': (1, 2), 'Rectum': (5, 2), 'Liver': (3, 10), 'Bones': (4, 4),
                         'Thyroid': (6, 6)}.items():
        m = np.zeros((8, 20, 20), np.uint8)
        m[z, y:y + 3, 2:5] = 1
        sitk.WriteImage(volume(m), str(tmp_path / f'mask_{name}.nii.gz'))
    masks, unknown = fetch_sb.named_masks(sorted(tmp_path.glob('mask_*.nii.gz')), ct)
    assert sorted(masks) == ['colon', 'liver'] and masks['colon'].sum() == 18  # colon = large intestine + rectum
    assert unknown == ['Thyroid']  # Bones: known and left out; Thyroid: not in the map -> reported
    names = ['Liver', 'Kidney Right', 'Gall Bladder', 'Large Intestine', 'Breast Left', 'UteroCervix', 'Femoral Head Lef',
             'Thyroid']  # as list_rt_structs gives them on Kaggle: spaces, where the mask files have hyphens
    assert fetch_sb.unknown(names) == ['Thyroid']
    assert [n for n in names if fetch_sb.roi_key(n) in fetch_sb.MAPS['pediatric']] == [
        'Liver', 'Kidney Right', 'Gall Bladder', 'Large Intestine']  # what one_patient asks dcmrtstruct2nii to rasterise


def test_split_is_seeded_70_10_20_per_dataset(tmp_path, classes):
    cases = tmp_path / 'sb' / 'prepared' / 'cases'
    cases.mkdir(parents=True)
    for k in range(10):
        (cases / f'kits23_case_{k:05d}.json').write_text(json.dumps(dict(dataset='kits23', labelled_slices=5)))
    fetch_sb.write_index(tmp_path / 'sb', classes)
    s = json.loads((tmp_path / 'sb' / 'prepared' / 'splits.json').read_text())['splits']
    assert [len(s[k]) for k in ('train', 'val', 'test')] == [7, 1, 2]
    fetch_sb.write_index(tmp_path / 'sb', classes)
    assert json.loads((tmp_path / 'sb' / 'prepared' / 'splits.json').read_text())['splits'] == s  # the same every time


def test_maps_agree_with_the_site_label_sets():
    sets = yaml.safe_load((fetch_sb.HERE / 'configs' / 'label_sets' / 'sb.yaml').read_text())['sites']
    for ds, table in fetch_sb.MAPS.items():
        mapped = {n.replace('<side>', s) for n in table.values() if n for s in ('left', 'right')}
        assert mapped == set(sets[ds]), ds
    assert sets['totalseg'] == ['*']


def test_merge_gives_training_one_root_and_prepared(tmp_path, classes):
    ts_root, ts_prep = tmp_path / 'ts' / 'root', tmp_path / 'ts' / 'prepared'
    (ts_prep / 'labels').mkdir(parents=True)
    for s in ('s0001', 's0002'):
        (ts_root / s).mkdir(parents=True)
        sitk.WriteImage(volume(np.zeros((4, 8, 8), np.int16)), str(ts_root / s / 'ct.nii.gz'))
        sitk.WriteImage(volume(np.ones((4, 8, 8), np.uint8)), str(ts_prep / 'labels' / f'{s}.nii.gz'))
    (ts_prep / 'splits.json').write_text(json.dumps({'splits': {'train': ['s0001'], 'val': [], 'test': ['s0002']}}))
    (ts_prep / 'subjects.csv').write_text('id,split,labelled_slices,meta_institute\ns0001,train,4,J\ns0002,test,4,J\n'
                                          's0003,excluded,0,J\n')
    (ts_prep / 'classes.json').write_text(classes.read_text())
    ct, lab = kidneys()
    case = tmp_path / 'src' / 'dataset' / 'case_00001'
    case.mkdir(parents=True)
    sitk.WriteImage(volume(ct), str(case / 'imaging.nii.gz'))
    sitk.WriteImage(volume(lab), str(case / 'segmentation.nii.gz'))
    fetch_sb.kits23(tmp_path / 'pkg', classes, src=tmp_path / 'src')
    fetch_sb.merge(tmp_path / 'sb', ts_root, ts_prep, [tmp_path / 'pkg'])
    root, prep = tmp_path / 'sb' / 'root', tmp_path / 'sb' / 'prepared'
    with open(prep / 'subjects.csv') as fh:
        site = {r['id']: (r['split'], r['meta_dataset']) for r in csv.DictReader(fh)}
    assert site == {'s0001': ('train', 'totalseg'), 's0002': ('test', 'totalseg'), 'kits23_case_00001': ('train', 'kits23')}
    ids, items = data.split_items(root, prep, 'train')  # exactly what train.py reads
    assert ids == ['s0001', 'kits23_case_00001'] and all(c.exists() and l.exists() for c, l in items)


def test_a_relative_output_path_is_refused(monkeypatch):
    monkeypatch.setattr('sys.argv', ['fetch_sb.py', 'kits23', '--out', 'C:/Program Files/Git/kaggle/working/kits23'])
    if fetch_sb.Path('C:/x').is_absolute():  # on Windows that is absolute; the case to catch is Kaggle's Linux
        monkeypatch.setattr('sys.argv', ['fetch_sb.py', 'kits23', '--out', 'kaggle/working/kits23'])
    with pytest.raises(SystemExit, match='absolute'):
        fetch_sb.main()


def test_pairs_keeps_patients_with_one_ct_and_one_rtstruct():
    s = lambda p, m, u: dict(PatientID=p, Modality=m, SeriesInstanceUID=u)
    series = [s('B', 'CT', 'b1'), s('B', 'RTSTRUCT', 'b2'), s('A', 'RTSTRUCT', 'a2'), s('A', 'CT', 'a1'),
              s('C', 'CT', 'c1'), s('D', 'CT', 'd1'), s('D', 'CT', 'd3'), s('D', 'RTSTRUCT', 'd2')]
    assert fetch_sb.pairs(series) == {'A': ('a1', 'a2'), 'B': ('b1', 'b2')}  # C: no contours, D: two CTs (ambiguous)
    assert list(fetch_sb.pairs(series)) == ['A', 'B']  # sorted: --part / --parts split the same way in every kernel
