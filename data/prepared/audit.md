# Dataset audit

- Root: `data\TotalSegmentator_v3`
- Format: NIfTI (`ct.nii.gz` + one binary `segmentations/<structure>.nii.gz` per structure)
- Subjects found: 1939; with a meta.csv row: 1939; meta columns: image_id, age, institute, study_type, split, manufacturer, scanner_model, kvp, convolution_kernel, slice_thickness, pathology, pathology_location, gender
- Unreadable subjects: 0; with a mask on a different grid: 0; missing some mask files: 0; excluded from splits: 44
- Structures (classes): 117 + background; ids = 1 + alphabetical index (see `classes.json`)
- Channels: 1 (CT, HU); pixel types: {'16-bit signed integer': 1939}; orientations: {'RAS': 1939}
- Axial slices min/median/max: 22 / 210 / 1266; labelled slices: 0 / 207 / 912
- Spacing x / y / z in mm (min/median/max): 1.5 / 1.5 / 1.5 | 1.5 / 1.5 / 1.5 | 1.5 / 1.5 / 1.5
- HU range: min -32752.0, max 32763.0; subjects with values below -1024: 1932
- Non-binary mask voxels: 11; overlapping structure voxels: 8323229 in 1858 subjects (later class id wins)
- Split: official `split` column of meta.csv; it has no validation scans, so 10% of each institute's training subjects (seed 0) form the validation split. Sizes: {'train': 1608, 'val': 178, 'test': 109}; labelled axial slices: {'train': 398348, 'val': 45879, 'test': 28659}
- Patient identifier column: none, so each image is treated as its own patient and leakage between scans of the same patient cannot be ruled out; groups spanning splits: 0

## `institute` per split

| value | train | val | test |
|---|---|---|---|
| (blank) | 247 | 27 | 25 |
| A | 79 | 9 | 8 |
| B | 45 | 5 | 3 |
| C | 105 | 12 | 10 |
| D | 2 | 0 | 1 |
| E | 48 | 5 | 5 |
| F | 5 | 0 | 1 |
| G | 19 | 2 | 0 |
| H | 1 | 0 | 0 |
| I | 1 | 0 | 0 |
| J | 1050 | 117 | 55 |
| K | 6 | 1 | 1 |

## `study_type` per split

| value | train | val | test |
|---|---|---|---|
| (blank) | 247 | 27 | 25 |
| ct abdomen | 51 | 3 | 6 |
| ct abdomen / pelvis | 6 | 1 | 0 |
| ct abdomen-pelvis | 126 | 18 | 11 |
| ct angiography abdomen-pelvis | 15 | 3 | 1 |
| ct angiography abdomen-pelvis-leg | 12 | 2 | 1 |
| ct angiography chest | 14 | 0 | 0 |
| ct angiography chest-abdomen-pelvis | 14 | 2 | 2 |
| ct angiography head | 56 | 6 | 3 |
| ct angiography neck | 4 | 1 | 1 |
| ct angiography neck-thx-abd-pelvis-leg | 49 | 2 | 1 |
| ct angiography pelvis-leg | 14 | 1 | 2 |
| ct aortic valve | 29 | 4 | 1 |
| ct artrium | 10 | 3 | 0 |
| ct chest | 18 | 1 | 0 |
| ct chest-abdomen | 45 | 6 | 3 |
| ct chest-abdomen-pelvis | 136 | 18 | 11 |
| ct chest-chest | 35 | 3 | 1 |
| ct chest-neck | 68 | 8 | 3 |
| ct coronary arteries | 3 | 0 | 0 |
| ct gesichtshead | 36 | 4 | 1 |
| ct head | 106 | 10 | 6 |
| ct headbasis-felsenleg | 3 | 1 | 1 |
| ct heart | 27 | 6 | 1 |
| ct heart-thorakale aorta | 39 | 6 | 1 |
| ct hip | 3 | 0 | 1 |
| ct intervention | 36 | 3 | 1 |
| ct lower limb | 14 | 1 | 0 |
| ct lower limb both | 4 | 0 | 0 |
| ct med. rea | 6 | 0 | 0 |
| ct neck | 61 | 2 | 2 |
| ct neck-chest-abdomen-pelvis | 92 | 10 | 12 |
| ct operation | 11 | 1 | 0 |
| ct orbita | 3 | 1 | 0 |
| ct pelvis | 45 | 6 | 4 |
| ct polytrauma | 115 | 6 | 4 |
| ct polytrauma head | 2 | 0 | 0 |
| ct spine | 34 | 5 | 2 |
| ct upper leg | 8 | 2 | 1 |
| ct upper limb both | 1 | 0 | 0 |
| ct whole body | 4 | 2 | 0 |
| pet ct onko infekt | 6 | 3 | 0 |

## `manufacturer` per split

| value | train | val | test |
|---|---|---|---|
| (blank) | 212 | 26 | 16 |
| ge | 191 | 21 | 21 |
| not available | 1 | 0 | 0 |
| philips | 61 | 7 | 6 |
| siemens | 1140 | 124 | 66 |
| toshiba | 3 | 0 | 0 |

## `gender` per split

| value | train | val | test |
|---|---|---|---|
| (blank) | 13 | 2 | 1 |
| f | 686 | 64 | 52 |
| m | 909 | 112 | 56 |

## Class frequencies (subjects containing the class)

| id | class | subjects | voxels | axial slices |
|---|---|---|---|---|
| 1 | adrenal_gland_left | 1141 | 1292583 | 26899 |
| 2 | adrenal_gland_right | 1176 | 1139747 | 25120 |
| 3 | aorta | 1504 | 73238553 | 217816 |
| 4 | atrial_appendage_left | 894 | 1767610 | 13841 |
| 5 | autochthon_left | 1581 | 127009808 | 301979 |
| 6 | autochthon_right | 1580 | 125770667 | 302662 |
| 7 | brachiocephalic_trunk | 941 | 1349254 | 17424 |
| 8 | brachiocephalic_vein_left | 956 | 2922416 | 27291 |
| 9 | brachiocephalic_vein_right | 967 | 1390995 | 19366 |
| 10 | brain | 596 | 164228577 | 43230 |
| 11 | clavicula_left | 977 | 5704188 | 38055 |
| 12 | clavicula_right | 972 | 5953519 | 37891 |
| 13 | colon | 1296 | 202697564 | 187900 |
| 14 | common_carotid_artery_left | 992 | 1254306 | 51510 |
| 15 | common_carotid_artery_right | 949 | 826199 | 36637 |
| 16 | costal_cartilages | 1386 | 42855097 | 164040 |
| 17 | duodenum | 1104 | 14567316 | 53337 |
| 18 | esophagus | 1447 | 10328790 | 144338 |
| 19 | femur_left | 875 | 46726512 | 77433 |
| 20 | femur_right | 848 | 45156431 | 74160 |
| 21 | gallbladder | 953 | 6801082 | 24455 |
| 22 | gluteus_maximus_left | 904 | 122941356 | 107311 |
| 23 | gluteus_maximus_right | 904 | 122424502 | 106203 |
| 24 | gluteus_medius_left | 925 | 54676569 | 71135 |
| 25 | gluteus_medius_right | 914 | 53068005 | 77450 |
| 26 | gluteus_minimus_left | 866 | 13263164 | 43794 |
| 27 | gluteus_minimus_right | 857 | 14165911 | 48908 |
| 28 | heart | 1286 | 171920657 | 81993 |
| 29 | hip_left | 960 | 82274356 | 114616 |
| 30 | hip_right | 944 | 81545238 | 113311 |
| 31 | humerus_left | 839 | 13708883 | 44387 |
| 32 | humerus_right | 830 | 14347266 | 44635 |
| 33 | iliac_artery_left | 936 | 4263910 | 92223 |
| 34 | iliac_artery_right | 930 | 4262537 | 93957 |
| 35 | iliac_vena_left | 928 | 7029409 | 87179 |
| 36 | iliac_vena_right | 916 | 5753102 | 87097 |
| 37 | iliopsoas_left | 1179 | 63829208 | 171107 |
| 38 | iliopsoas_right | 1176 | 61247830 | 172293 |
| 39 | inferior_vena_cava | 1339 | 21458838 | 145651 |
| 40 | kidney_cyst_left | 350 | 2001177 | 5618 |
| 41 | kidney_cyst_right | 319 | 1666724 | 4597 |
| 42 | kidney_left | 1147 | 39565932 | 63907 |
| 43 | kidney_right | 1119 | 39018875 | 62032 |
| 44 | liver | 1311 | 495464145 | 114427 |
| 45 | lung_lower_lobe_left | 1395 | 238549862 | 124951 |
| 46 | lung_lower_lobe_right | 1374 | 269435693 | 116297 |
| 47 | lung_middle_lobe_right | 1250 | 105670288 | 68204 |
| 48 | lung_upper_lobe_left | 1438 | 264330450 | 136056 |
| 49 | lung_upper_lobe_right | 1214 | 213908732 | 81983 |
| 50 | pancreas | 1162 | 19187149 | 52996 |
| 51 | portal_vein_and_splenic_vein | 1138 | 6221272 | 37305 |
| 52 | prostate | 512 | 3521588 | 10031 |
| 53 | pulmonary_vein | 1094 | 5660100 | 35200 |
| 54 | rib_left_1 | 978 | 2369650 | 37567 |
| 55 | rib_left_10 | 1241 | 4352717 | 87167 |
| 56 | rib_left_11 | 1200 | 2792721 | 73693 |
| 57 | rib_left_12 | 1083 | 1068763 | 40670 |
| 58 | rib_left_2 | 993 | 2812764 | 45269 |
| 59 | rib_left_3 | 1034 | 3255263 | 53263 |
| 60 | rib_left_4 | 1118 | 4021063 | 61894 |
| 61 | rib_left_5 | 1218 | 4670923 | 70606 |
| 62 | rib_left_6 | 1282 | 5589755 | 81420 |
| 63 | rib_left_7 | 1259 | 6133190 | 91607 |
| 64 | rib_left_8 | 1258 | 5486293 | 96615 |
| 65 | rib_left_9 | 1256 | 5220084 | 92951 |
| 66 | rib_right_1 | 980 | 2385210 | 37472 |
| 67 | rib_right_10 | 1225 | 4334731 | 86352 |
| 68 | rib_right_11 | 1211 | 2733927 | 73741 |
| 69 | rib_right_12 | 1093 | 1052514 | 41884 |
| 70 | rib_right_2 | 1002 | 2811036 | 44623 |
| 71 | rib_right_3 | 1036 | 3201725 | 51842 |
| 72 | rib_right_4 | 1106 | 4019330 | 59150 |
| 73 | rib_right_5 | 1195 | 4768369 | 67052 |
| 74 | rib_right_6 | 1237 | 5548689 | 77252 |
| 75 | rib_right_7 | 1223 | 6145803 | 88915 |
| 76 | rib_right_8 | 1225 | 5638832 | 93937 |
| 77 | rib_right_9 | 1221 | 5333917 | 90825 |
| 78 | sacrum | 919 | 51811678 | 76222 |
| 79 | scapula_left | 1133 | 20785130 | 91095 |
| 80 | scapula_right | 1118 | 21369370 | 90210 |
| 81 | skull | 847 | 90459531 | 63714 |
| 82 | small_bowel | 1173 | 234457017 | 135517 |
| 83 | spinal_cord | 1796 | 25800246 | 315061 |
| 84 | spleen | 1246 | 75140934 | 66266 |
| 85 | sternum | 1355 | 16472424 | 106918 |
| 86 | stomach | 1274 | 106771821 | 76148 |
| 87 | subclavian_artery_left | 984 | 2044465 | 28752 |
| 88 | subclavian_artery_right | 947 | 1824464 | 20457 |
| 89 | superior_vena_cava | 1038 | 5219586 | 45605 |
| 90 | thyroid_gland | 929 | 3407022 | 23840 |
| 91 | trachea | 1066 | 8990106 | 71297 |
| 92 | urinary_bladder | 865 | 45297715 | 32020 |
| 93 | vertebrae_C1 | 569 | 1901181 | 8240 |
| 94 | vertebrae_C2 | 563 | 1935272 | 11666 |
| 95 | vertebrae_C3 | 408 | 1293216 | 6633 |
| 96 | vertebrae_C4 | 423 | 1292086 | 6852 |
| 97 | vertebrae_C5 | 521 | 1446731 | 7763 |
| 98 | vertebrae_C6 | 763 | 1806453 | 9910 |
| 99 | vertebrae_C7 | 929 | 3281589 | 15174 |
| 100 | vertebrae_L1 | 1122 | 15167321 | 35024 |
| 101 | vertebrae_L2 | 1015 | 14963284 | 32787 |
| 102 | vertebrae_L3 | 943 | 15585444 | 30271 |
| 103 | vertebrae_L4 | 942 | 15868140 | 28180 |
| 104 | vertebrae_L5 | 903 | 15130282 | 28052 |
| 105 | vertebrae_L6 | 24 | 441072 | 807 |
| 106 | vertebrae_T1 | 945 | 5505423 | 21034 |
| 107 | vertebrae_T10 | 1223 | 12148788 | 36792 |
| 108 | vertebrae_T11 | 1233 | 13549258 | 36117 |
| 109 | vertebrae_T12 | 1210 | 14516509 | 36282 |
| 110 | vertebrae_T2 | 968 | 5738102 | 24649 |
| 111 | vertebrae_T3 | 982 | 5547725 | 24443 |
| 112 | vertebrae_T4 | 972 | 5781768 | 24779 |
| 113 | vertebrae_T5 | 968 | 5951051 | 26909 |
| 114 | vertebrae_T6 | 997 | 6216749 | 29744 |
| 115 | vertebrae_T7 | 1044 | 7089358 | 32968 |
| 116 | vertebrae_T8 | 1127 | 8253399 | 35250 |
| 117 | vertebrae_T9 | 1197 | 10071064 | 36810 |

## Excluded subjects

- s1409: no labelled voxels
- s1412: no labelled voxels
- s1421: no labelled voxels
- s1424: no labelled voxels
- s1425: no labelled voxels
- s1426: no labelled voxels
- s1443: no labelled voxels
- s1448: no labelled voxels
- s1468: no labelled voxels
- s1473: no labelled voxels
- s1477: no labelled voxels
- s1480: no labelled voxels
- s1489: no labelled voxels
- s1491: no labelled voxels
- s1492: no labelled voxels
- s1495: no labelled voxels
- s1498: no labelled voxels
- s1505: no labelled voxels
- s1510: no labelled voxels
- s1511: no labelled voxels
- s1516: no labelled voxels
- s1518: no labelled voxels
- s1520: no labelled voxels
- s1548: no labelled voxels
- s1571: no labelled voxels
- s1588: no labelled voxels
- s1595: no labelled voxels
- s1608: no labelled voxels
- s1609: no labelled voxels
- s1618: no labelled voxels
- s1694: no labelled voxels
- s1795: no labelled voxels
- s1796: no labelled voxels
- s1810: no labelled voxels
- s1818: no labelled voxels
- s1860: no labelled voxels
- s1966: no labelled voxels
- s1970: no labelled voxels
- s1993: no labelled voxels
- s2062: no labelled voxels
- s2087: no labelled voxels
- s2092: no labelled voxels
- s2098: no labelled voxels
- s2104: no labelled voxels
