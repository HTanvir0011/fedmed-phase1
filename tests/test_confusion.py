"""phase2_confusion: collect on a synthetic prediction with one error of each kind, then classify."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import SimpleITK as sitk

import phase2_confusion as C

NAMES = ['background', 'kidney_left', 'kidney_right', 'liver', 'rib_left_3', 'rib_left_4', 'spleen', 'brain']


def test_collect_and_classify(tmp_path):
    lab = np.zeros((4, 10, 10), np.uint8)
    lab[0, 0:2, 0:2], lab[0, 0:2, 5:7], lab[1, 0:3, 0:3] = 1, 2, 3          # kidneys, liver
    lab[2, 0:2, 0:2], lab[2, 4:6, 0:2], lab[3, 0:2, 0:2] = 4, 5, 6          # rib_left_3, rib_left_4, spleen; brain absent
    pred = np.zeros_like(lab)
    pred[0, 0:2, 0:2], pred[0, 0:2, 5:7] = 2, 1                             # kidneys swapped
    pred[2, 0:2, 0:2] = 5                                                   # rib 4 drawn on rib 3; rib 3 and liver missed
    pred[3, 6:8, 6:8], pred[3, 9, 9] = 6, 7                                 # spleen on background; brain: false alarm
    prep, nd = tmp_path / 'prep', tmp_path / 'in' / 'fedmed-dx-s0' / 'dx' / 'SA_fedclasp_s0' / 'nifti'
    (prep / 'labels').mkdir(parents=True)
    nd.mkdir(parents=True)
    (prep / 'classes.json').write_text(json.dumps({n: i for i, n in enumerate(NAMES)}))
    sitk.WriteImage(sitk.GetImageFromArray(lab), str(prep / 'labels' / 's0001.nii.gz'))
    sitk.WriteImage(sitk.GetImageFromArray(pred), str(nd / 's0001_auto_PB.nii.gz'))
    C.collect(SimpleNamespace(prepared=prep, inputs=tmp_path / 'in', out=tmp_path / 'conf'))
    df = pd.read_csv(tmp_path / 'conf' / 'fedmed-dx-s0__SA_fedclasp_s0.csv')
    assert set(df['mode']) == {'auto_PB'} and df.voxels.sum() == lab.size
    t, fa = C.classify(df, dict(enumerate(NAMES)))
    got = dict(zip(t.ref.map(dict(enumerate(NAMES))), t.category))
    assert got == {'kidney_left': 'left-right twin', 'kidney_right': 'left-right twin', 'liver': 'missed',
                   'rib_left_3': 'missed', 'rib_left_4': 'neighbouring level', 'spleen': 'background'}
    assert t.set_index('ref').offset[5] == -1 and t.offset.notna().sum() == 1  # rib 4 landed one level cranial
    assert fa.tolist() == [1]  # brain predicted, not in the scan
