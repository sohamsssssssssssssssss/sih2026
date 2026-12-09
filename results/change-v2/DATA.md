# CHANGE-V2 data facts (OSCD archive)

Facts read from the archive on 9 Dec 2026, after registration. Aggregates and hashes only. The data is licensed CC BY-NC-SA and is not in this repository. See [docs/gates/CHANGE-V2.md](../../docs/gates/CHANGE-V2.md), Amendment 1.

## Archive

- Layout: `images/<city>/` (`imgs_1`, `imgs_2`, `imgs_1_rect`, `imgs_2_rect`, `dates.txt`), `train_labels/<city>/cm/`, `test_labels/<city>/cm/`, `images/train.txt`, `images/test.txt`.
- Split: 14 train and 10 test cities, as registered.
- `train.txt` SHA-256 `3a46a6f591addb51d7272c64c90ca152996abf8edc42be4173671e5defde9b18`; `test.txt` SHA-256 `53fc7d81ff6776f37251d3853c5a5bbdb529e0a0e649c4ababc433fb5eee40cb`.
- All 1398 archive files hashed. SHA-256 of the sorted `<sha>  <relative path>` listing of every file: `cf9953dbbde515841085169458032c73b0b708b0f5970b217e9eed68d80516ba`.
- SHA-256 of every file the runner reads (`_rect` B02/B03/B04/B08 for both dates, the label TIF, `dates.txt`, `train.txt`, `test.txt`): [archive-sha256.txt](archive-sha256.txt) (242 files).

## Resolved open items from the gate report

| Open item | Answer |
| --- | --- |
| City names | Train: aguasclaras, bercy, bordeaux, nantes, paris, rennes, saclay_e, abudhabi, cupertino, pisa, beihai, hongkong, beirut, mumbai. Test: brasilia, montpellier, norcia, rio, saclay_w, valencia, dubai, lasvegas, milano, chongqing. |
| Pixel counts | Table below. Train 6,517,578 px, 149,190 change (2.29%). Test 3,077,936 px, 159,077 change (5.17%). |
| Label encoding | `<city>-cm.tif`: 1 = no change, 2 = change, all 24 cities. `cm.png` is not used (aguasclaras is not a clean 0/255 image). |
| Dtype and grid | `_rect` bands are uint16 with no georeference. For every city, t1 and t2 `_rect` bands and the label share one shape. |
| Are `_rect` B02/B03/B04/B08 native 10 m? | Bit-identical to the native files for both dates in 20 cities, and for date 1 in the other four. For date 2 in **saclay_e, abudhabi, hongkong (train) and saclay_w (test)**, the native grid differs (for example saclay_e 631 x 679 native against 639 x 688) and the authors resampled it with an unknown method. |
| Resampling method of `_rect` | Not documented in the archive README. |
| Acquisition dates | In `dates.txt` for every city (table below). Range 2015-07-04 to 2018-04-02. |
| Archive hash | Above. |

## Per city

| City | Split | Size (H x W) | Pixels | Change px | Change share | Date 1 | Date 2 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| abudhabi | train | 799 x 785 | 627,215 | 23,592 | 3.76% | 20160120 | 20180328 |
| aguasclaras | train (validation) | 471 x 525 | 247,275 | 4,056 | 1.64% | 20150916 | 20171015 |
| beihai | train | 902 x 772 | 696,344 | 17,318 | 2.49% | 20161209 | 20180309 |
| beirut | train | 1180 x 1070 | 1,262,600 | 33,918 | 2.69% | 20150820 | 20171003 |
| bercy | train | 395 x 360 | 142,200 | 1,046 | 0.74% | 20161130 | 20170829 |
| bordeaux | train | 517 x 461 | 238,337 | 2,380 | 1.00% | 20160504 | 20171026 |
| cupertino | train | 1015 x 788 | 799,820 | 18,942 | 2.37% | 20150918 | 20180326 |
| hongkong | train | 695 x 540 | 375,300 | 13,379 | 3.56% | 20160927 | 20180323 |
| mumbai | train (validation) | 858 x 557 | 477,906 | 12,244 | 2.56% | 20151130 | 20180319 |
| nantes | train | 522 x 582 | 303,804 | 3,449 | 1.14% | 20150821 | 20171014 |
| paris | train (validation) | 408 x 390 | 159,120 | 458 | 0.29% | 20161130 | 20171107 |
| pisa | train | 776 x 718 | 557,168 | 9,130 | 1.64% | 20150704 | 20180211 |
| rennes | train | 339 x 563 | 190,857 | 4,932 | 2.58% | 20150821 | 20170621 |
| saclay_e | train | 639 x 688 | 439,632 | 4,346 | 0.99% | 20160315 | 20170829 |
| brasilia | test | 433 x 469 | 203,077 | 5,242 | 2.58% | 20150916 | 20171017 |
| chongqing | test | 730 x 544 | 397,120 | 28,637 | 7.21% | 20170414 | 20180402 |
| dubai | test | 774 x 634 | 490,716 | 48,689 | 9.92% | 20151211 | 20180330 |
| lasvegas | test | 824 x 716 | 589,984 | 45,270 | 7.67% | 20150820 | 20180205 |
| milano | test | 545 x 558 | 304,110 | 2,419 | 0.80% | 20161228 | 20180122 |
| montpellier | test | 426 x 451 | 192,126 | 13,054 | 6.79% | 20150812 | 20171030 |
| norcia | test | 241 x 385 | 92,785 | 1,227 | 1.32% | 20150711 | 20171018 |
| rio | test | 353 x 426 | 150,378 | 8,552 | 5.69% | 20160424 | 20171011 |
| saclay_w | test | 639 x 688 | 439,632 | 5,018 | 1.14% | 20160315 | 20170829 |
| valencia | test | 458 x 476 | 218,008 | 969 | 0.44% | 20160730 | 20171107 |

Sizes run from 241 x 385 (norcia) to 1180 x 1070 (beirut).

## Pack

Built by `python -m change.oscd_runner build-pack`, outside the repository.

- Validation cities (seed 17, gate section 2): aguasclaras, mumbai, paris.
- Normalisation fitted on the other 11 train cities, both dates pooled, raw uint16 values (mean B02/B03/B04/B08 = 1385.7, 1313.1, 1332.5, 2036.7; std = 432.6, 561.3, 796.5, 895.3).
- `MANIFEST.json` SHA-256: **`229de8cbd79e3e2519ff620a5fc5d1413d46e763372bb859ddbf9257c700fc33`**. It holds the SHA-256 of every per-city `.npz`.
