# Results – LiDAR Lens Dülmen

Newest results at the top of each section. Results up to 2026-11-27 are for the **teacher side** (CLIP on DOP); from 2026-11-28 on there are trained point cloud encoders (`dl_v1` ...).

## 2026-12-17 – `dl_v3` and `dl_v3_rot90` on val: OSM ground truth (14 classes) and 10 manual queries
Runs `dl_v3` (`best.pt`, epoch 27) and `dl_v3_rot90` (epoch 7, see D); GeoRSCLIP ViT-H/14, prompt "an aerial photo of {}"; split **val**, 11,045 patches (12 of the 11,057 val patches have fewer than 1,000 points and are skipped). Everything below is val only; the test split was not evaluated (decision 2026-12-12, see "Limits"). Outputs in `data/evaluation/dl_v3_val/` and `data/evaluation/dl_v3_rot90_val/`. Sections A (OSM metrics) and the detail tables show `dl_v3`; the `dl_v3_rot90` OSM metrics are in its `osm_summary.txt` and summarised in D.

**New split (2026-12).** The 2 km split had only fields and forests in val. Now 500 m blocks, 70/15/15, stratified by the share of LAZ class 20 (`make_split.py`): train 51,616 / val 11,057 / test 11,225 patches (825 blocks). Runs trained on the old split (`dl_v1`, `dl_v2`, ...) are not comparable with `dl_v3` numbers.

**Check 1 (matching recall LiDAR → own DOP, val):** r@1 0.0158, r@5 0.0666, r@10 0.1005, median rank 564 of 11,045 (chance r@1 9.1e-5).

### A. Automatic evaluation with OSM labels
`make_osm_labels.py` → `evaluate_osm.py` → `plot_osm_top10.py`; classes and query phrases are fixed in `pipeline/05_evaluate/eval_classes.json`.

- **Source:** OSM via Overpass (osmnx), snapshot **2024-12-31** (the LiDAR is from 2024). `natural=water`, `waterway=stream` and `power=tower` come from **current OSM**, as does `building=house` (not used in the final 14 classes): the dated Overpass query for these tags aborts with "Query run out of memory using about 2048 MB of RAM" on the public server (checked 2026-12-11 for water in overpass-turbo, 2026-12-12 for stream and tower). Objects mapped after 2024-12-31 therefore count as positives for these tags.
- **Label rule:** a patch is positive if any OSM feature of the class **intersects** the 50 m patch (decision 2026-12-12). History: first a minimum area share (30–70 %, then 10 %, then 15 % for all area classes); the top-10 pictures of football_pitch and cemetery showed visible objects labelled 0 (object at the patch edge or not mapped), so the rule was loosened after looking at val results. Side effect: a patch that only touches an object counts as positive.
- **Labels are a lower bound** (OSM is incomplete): absolute values are too low, the comparison of the three variants is fair (same labels).
- **Variants:** DOP (teacher vector of the DOP crop), LiDAR (fine-tuned encoder), DOP + LiDAR (mean of both normalised vectors); same text vector, same patches.
- **Metrics:** P@10 only for classes with at least 20 positives in val; R-prec = P@min(R,10) for smaller classes; AP over the full ranking; classes with fewer than 5 positives are DROP and not in the means. chance = R / N.

| Class | OSM filter | Source | OSM features | Patches train / val / test | Metric status (val) |
|---|---|---|---|---|---|
| water | `natural=water` | current OSM | 365 | 1045 / 205 / 227 | P@10 |
| cemetery | `landuse=cemetery` | snapshot | 11 | 121 / 14 / 20 | R-prec/AP only |
| industrial_area | `landuse=industrial` | snapshot | 25 | 460 / 192 / 261 | P@10 |
| football_pitch | `leisure=pitch`, `sport` contains soccer | snapshot | 29 | 116 / 26 / 16 | P@10 |
| tennis_courts | `leisure=pitch`, `sport` contains tennis | snapshot | 26 | 31 / 0 / 0 | DROP |
| playground | `leisure=playground` | snapshot | 72 | 127 / 29 / 15 | P@10 |
| stream_river | `waterway=river` or `stream` (canals excluded) | river: snapshot, stream: current OSM | 718 | 3010 / 589 / 698 | P@10 |
| railway | `railway=rail` | snapshot | 118 | 716 / 81 / 93 | P@10 |
| motorway | `highway=motorway` or `trunk` | snapshot | 93 | 354 / 143 / 127 | P@10 |
| roundabout | `junction=roundabout` | snapshot | 12 | 17 / 2 / 6 | DROP |
| bridge | `bridge` set and not `no` | snapshot | 252 | 203 / 45 / 33 | P@10 |
| bus_stop | `highway=bus_stop` | snapshot | 407 | 253 / 54 / 51 | P@10 |
| wind_turbine | `power=generator`, `generator:source=wind` | snapshot | 13 | 6 / 1 / 4 | DROP |
| power_pylon | `power=tower` | current OSM | 60 | 33 / 14 / 11 | R-prec/AP only |

**P@10 (OSM labels), classes with R ≥ 20**

| Class | R (val) | chance | DOP | LiDAR | DOP + LiDAR |
|---|---|---|---|---|---|
| water | 193 | 0.017 | 0.90 | 1.00 | 1.00 |
| industrial_area | 192 | 0.017 | 0.90 | 1.00 | 1.00 |
| football_pitch | 26 | 0.002 | 0.80 | 0.80 | 0.80 |
| playground | 29 | 0.003 | 0.10 | 0.10 | 0.20 |
| stream_river | 589 | 0.053 | 0.50 | 0.60 | 0.80 |
| railway | 81 | 0.007 | 0.80 | 1.00 | 1.00 |
| motorway | 143 | 0.013 | 1.00 | 1.00 | 1.00 |
| bridge | 45 | 0.004 | 0.80 | 0.90 | 1.00 |
| bus_stop | 54 | 0.005 | 0.00 | 0.10 | 0.10 |

**R-prec = P@min(R,10) (OSM labels)**

| Class | R (val) | chance | DOP | LiDAR | DOP + LiDAR |
|---|---|---|---|---|---|
| water | 193 | 0.017 | 0.90 | 1.00 | 1.00 |
| cemetery | 14 | 0.001 | 0.70 | 0.50 | 0.70 |
| industrial_area | 192 | 0.017 | 0.90 | 1.00 | 1.00 |
| football_pitch | 26 | 0.002 | 0.80 | 0.80 | 0.80 |
| tennis_courts | 0 | 0.000 | – | – | – |
| playground | 29 | 0.003 | 0.10 | 0.10 | 0.20 |
| stream_river | 589 | 0.053 | 0.50 | 0.60 | 0.80 |
| railway | 81 | 0.007 | 0.80 | 1.00 | 1.00 |
| motorway | 143 | 0.013 | 1.00 | 1.00 | 1.00 |
| roundabout | 2 | 0.000 | 0.50 | 0.00 | 0.50 |
| bridge | 45 | 0.004 | 0.80 | 0.90 | 1.00 |
| bus_stop | 54 | 0.005 | 0.00 | 0.10 | 0.10 |
| wind_turbine | 1 | 0.000 | 0.00 | 0.00 | 0.00 |
| power_pylon | 14 | 0.001 | 0.20 | 0.90 | 0.50 |

**AP (OSM labels)**

| Class | R (val) | chance | DOP | LiDAR | DOP + LiDAR |
|---|---|---|---|---|---|
| water | 193 | 0.017 | 0.330 | 0.291 | 0.417 |
| cemetery | 14 | 0.001 | 0.599 | 0.387 | 0.571 |
| industrial_area | 192 | 0.017 | 0.449 | 0.479 | 0.500 |
| football_pitch | 26 | 0.002 | 0.651 | 0.407 | 0.663 |
| tennis_courts | 0 | 0.000 | – | – | – |
| playground | 29 | 0.003 | 0.068 | 0.043 | 0.059 |
| stream_river | 589 | 0.053 | 0.126 | 0.125 | 0.136 |
| railway | 81 | 0.007 | 0.386 | 0.218 | 0.377 |
| motorway | 143 | 0.013 | 0.821 | 0.626 | 0.786 |
| roundabout | 2 | 0.000 | 0.504 | 0.058 | 0.504 |
| bridge | 45 | 0.004 | 0.410 | 0.380 | 0.504 |
| bus_stop | 54 | 0.005 | 0.053 | 0.044 | 0.053 |
| wind_turbine | 1 | 0.000 | 0.077 | 0.000 | 0.037 |
| power_pylon | 14 | 0.001 | 0.110 | 0.769 | 0.407 |

Means over classes (DROP excluded): P@10 (9 classes) DOP 0.644 / LiDAR 0.722 / DOP + LiDAR 0.767; R-prec (11 classes) 0.609 / 0.718 / 0.736; AP (11 classes) 0.364 / 0.343 / 0.407.

### B. Visual check of the OSM top-10 hits
All 420 top-10 cells per run (14 classes × 3 variants × 10) were rated by eye with the pictures from `plot_osm_top10.py` (column `visual` in `osm_top10.csv`; green frame = OSM 1, red = OSM 0, so the rating was not blind to the OSM label).

- **Rating consistency (checked 2026-12-17):** the DOP rows are identical in both runs and the same patch appears in several rows, but 20 patches (7 in the OSM check, 13 in the manual queries) had been rated differently in different cells. Resolved so that every patch has one rating per class or query in all four files: 13 patches took the `dl_v3_rot90` rating, 7 patches (power_pylon 4, car park with trees 3) where `dl_v3_rot90` itself was inconsistent were looked at again and set to 0. Before this, differences of 0.2–0.6 in the DOP P@10 between the two runs were rating noise. Backups: `*.bak_20261217` next to the `dl_v3` files and the `dl_v3_rot90` files.
- Agreement with OSM, `dl_v3`: 404 of 420 cells; 14 of the 190 OSM-0 cells were rated correct, 2 of the 230 OSM-1 cells wrong. `dl_v3_rot90`: 407 of 420; 13 of 199 and 0 of 221.
- Visual P@10 differs from OSM P@10 mainly for tennis_courts (OSM has 0 positives in val, so OSM P@10 is 0; by eye DOP 0.5, LiDAR 0.1, combination 0.3), water (DOP 0.9 → 1.0), stream_river (DOP 0.5 → 0.6), power_pylon (DOP 0.2 → 0.4) and bus_stop (OSM LiDAR and combination 0.1 → 0.0).
- Only the top-10 cells were rated, not the full ranking: AP stays OSM-only. Single rater.
- Mean visual P@10 over the 14 classes (DROP classes included, so not comparable with the OSM means): `dl_v3` 0.55 / 0.571 / 0.607, `dl_v3_rot90` 0.55 / 0.536 / 0.586 (DOP / LiDAR / combination).

| Class | `dl_v3`: DOP / LiDAR / mean | `dl_v3_rot90`: DOP / LiDAR / mean |
|---|---|---|
| water | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 |
| cemetery | 0.7 / 0.5 / 0.7 | 0.7 / 0.4 / 0.7 |
| industrial_area | 0.9 / 1.0 / 1.0 | 0.9 / 0.9 / 0.9 |
| football_pitch | 0.8 / 0.8 / 0.8 | 0.8 / 0.5 / 0.8 |
| tennis_courts | 0.5 / 0.1 / 0.3 | 0.5 / 0.1 / 0.3 |
| playground | 0.1 / 0.1 / 0.2 | 0.1 / 0.1 / 0.2 |
| stream_river | 0.6 / 0.6 / 0.8 | 0.6 / 0.6 / 0.7 |
| railway | 0.8 / 1.0 / 1.0 | 0.8 / 1.0 / 1.0 |
| motorway | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 |
| roundabout | 0.1 / 0.1 / 0.1 | 0.1 / 0.1 / 0.1 |
| bridge | 0.8 / 0.9 / 1.0 | 0.8 / 1.0 / 1.0 |
| bus_stop | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| wind_turbine | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| power_pylon | 0.4 / 0.9 / 0.6 | 0.4 / 0.8 / 0.5 |

### C. Manual queries (not in OSM)
10 fixed queries (`QUERIES` in `compare_search.py`, chosen 2026-12-12 before looking at any result), top 10 per variant rated by eye, not blind (`scoring.csv`, `manual_summary.csv`; ratings harmonised as described in B). R (pool) = patches rated correct in at least one of the three rows, a lower bound of the real number of positives in val; with R < 10, P@10 is capped at R/10, so R-prec is in `manual_summary.csv` as well. The DOP column is the same in both runs (it does not depend on the LiDAR model).

| Query | R (pool) v3 / rot90 | DOP (both runs) | LiDAR v3 | mean v3 | LiDAR rot90 | mean rot90 |
|---|---|---|---|---|---|---|
| farm with silos | 11 / 10 | 0.7 | 0.5 | 0.8 | 0.4 | 0.8 |
| building near lake | 9 / 9 | 0.6 | 0.5 | 0.5 | 0.6 | 0.4 |
| tree row at street | 6 / 7 | 0.5 | 0.3 | 0.4 | 0.3 | 0.4 |
| solar panels on roof | 16 / 15 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| greenhouse | 1 / 1 | 0.1 | 0.0 | 0.1 | 0.0 | 0.1 |
| construction site | 12 / 14 | 1.0 | 0.5 | 0.8 | 0.8 | 1.0 |
| car park with trees | 11 / 10 | 0.8 | 0.5 | 0.8 | 0.5 | 0.7 |
| large warehouse | 16 / 16 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| church | 0 / 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| sand pit | 17 / 18 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

- Mean P@10 over the 10 queries (DOP / LiDAR / combination): `dl_v3` 0.67 / 0.53 / 0.64, `dl_v3_rot90` 0.67 / 0.56 / 0.64.
- Over the 6 queries with R ≥ 10 (status ok): `dl_v3` 0.917 / 0.75 / 0.9, `dl_v3_rot90` 0.917 / 0.783 / 0.917.
- Mean R-prec over the 9 queries with R > 0: `dl_v3` 0.728 / 0.586 / 0.686, `dl_v3_rot90` 0.736 / 0.6 / 0.819. The `dl_v3_rot90` value of the combination is pushed up by greenhouse (R = 1, R-prec 1.0 from one patch).
- church: no correct hit in any row (R = 0, either no church in val or not found); greenhouse R = 1.

### D. `dl_v3` against `dl_v3_rot90`
Same data, split, teacher, learning rates and seed; `dl_v3`: no rotation copies, 30 epochs, 51,599 training patches; `dl_v3_rot90`: `--rot-copies 4` (206,396 training samples = 4 × 51,599), 15 epochs. Checkpoint by lowest val loss: `dl_v3` epoch 27 (val MSE 0.0890), `dl_v3_rot90` epoch 7 (0.0894); reference with the mean vector 0.1747.

| | `dl_v3` | `dl_v3_rot90` |
|---|---|---|
| matching recall r@1 / r@10 | 0.0158 / 0.1005 | 0.0148 / 0.1002 |
| median rank (of 11,045) | 564 | 561 |
| OSM mean P@10 (9 classes), DOP / LiDAR / combination | 0.644 / 0.722 / 0.767 | 0.644 / 0.678 / 0.733 |
| OSM mean R-prec (11 classes) | 0.609 / 0.718 / 0.736 | 0.609 / 0.664 / 0.709 |
| OSM mean AP (11 classes) | 0.364 / 0.343 / 0.407 | 0.364 / 0.343 / 0.403 |
| combination > DOP in AP | 7 of 11 classes | 7 of 11 classes |
| LiDAR > DOP in AP | 2 of 11 classes | 4 of 11 classes |

| Class | R (val) | AP LiDAR v3 | AP LiDAR rot90 | AP mean v3 | AP mean rot90 |
|---|---|---|---|---|---|
| water | 193 | 0.291 | 0.328 | 0.417 | 0.453 |
| cemetery | 14 | 0.387 | 0.335 | 0.571 | 0.530 |
| industrial_area | 192 | 0.479 | 0.500 | 0.500 | 0.510 |
| football_pitch | 26 | 0.407 | 0.325 | 0.663 | 0.646 |
| playground | 29 | 0.043 | 0.036 | 0.059 | 0.057 |
| stream_river | 589 | 0.125 | 0.135 | 0.136 | 0.141 |
| railway | 81 | 0.218 | 0.286 | 0.377 | 0.424 |
| motorway | 143 | 0.626 | 0.591 | 0.786 | 0.764 |
| bridge | 45 | 0.380 | 0.411 | 0.504 | 0.534 |
| bus_stop | 54 | 0.044 | 0.044 | 0.053 | 0.053 |
| power_pylon | 14 | 0.769 | 0.781 | 0.407 | 0.321 |

### What the numbers show
- With OSM labels the combination has the highest mean in all three metrics in both runs. With the manual queries DOP and the combination are close (mean P@10 0.67 vs. 0.64 in both runs; on the 6 queries with R ≥ 10: 0.917 vs. 0.90 for `dl_v3` and 0.917 vs. 0.917 for `dl_v3_rot90`), LiDAR alone is lower (0.53 / 0.56). The combination never clearly beats DOP in the manual queries, but with 10 queries a difference of one or two patches is within rating noise. The research question is **not answered yet**; the OSM result supports the combination, the manual result shows no gain.
- LiDAR is clearly better where height matters: power_pylon AP 0.769 / 0.781 (v3 / rot90) vs. 0.110 for DOP, visual P@10 0.9 / 0.8 vs. 0.4 (R = 14, small). DOP is better in the manual queries construction site (1.0 vs. 0.5 for `dl_v3`; the rot90 LiDAR reaches 0.8) and car park with trees (0.8 vs. 0.5), and has a higher AP than the combination for cemetery, motorway and playground (both runs).
- `dl_v3` and `dl_v3_rot90` differ little and not consistently (rot90 is better for LiDAR in water, railway, bridge, stream_river AP and in the manual queries construction site and building near lake, worse for football_pitch, cemetery, motorway and for the mean OSM P@10). Same val loss, fewer epochs for rot90. No clear winner; rot90 is an ablation of rotation augmentation, not an improvement.
- Weak for all variants: playground (P@10 0.1 / 0.1 / 0.2), bus_stop (0.0 by eye in all rows), stream_river AP about 0.13 (streams are narrow or under trees), roundabout and wind_turbine (too few positives).
- Not evaluable in Dülmen val: tennis_courts (0 positives), roundabout (2), wind_turbine (1) are DROP in OSM; church R = 0, greenhouse R = 1. They need more data (Münster run).

### Limits
- **Test split not used.** All numbers are val numbers. The label rule (area share → intersection) and the class list were changed after looking at val results, so the val numbers are slightly optimistic; there is no untouched final number. The test embeddings exist (`lidar_embeddings_dl_v3_test.npz`) but were not evaluated.
- Labels: current OSM for four tags; any-intersection rule gives positives for patches that only touch an object; OSM incomplete.
- Small classes (R < 20): P@10 changes in steps of 0.1 and one patch moves the value; R-prec and AP are given instead.
- Manual ratings: one rater, not blind; patches seen in several rows had been rated inconsistently before 2026-12-17 (see B), so only the harmonised ratings are used. The manual queries have different numbers of true instances, see R (pool).
- An earlier first run of the OSM evaluation (different thresholds and class list) is not kept and not comparable.

Reproduce: `python pipeline/05_evaluate/make_osm_labels.py --date 2024-12-31T00:00:00Z`, `python pipeline/05_evaluate/evaluate_osm.py --run dl_v3` (and `--run dl_v3_rot90`), `python pipeline/05_evaluate/compare_search.py --run dl_v3` (rate `scoring.csv`), `python pipeline/05_evaluate/compare_search.py --run dl_v3 --summarize`.

## 2026-11-28 – Text search on the val area: DOP vs. LiDAR vs. combined (`dl_v1`, first look)
`pipeline/04_embed/embed_lidar.py` (8,284 val patches, `dl_v1/best.pt`, MX550, 9 min) → `pipeline/05_evaluate/compare_search.py` (25 queries of `compare_backbones.py`, GeoRSCLIP text encoder, top 10 per variant). Pictures and `scoring.csv` in `data/evaluation/dl_v1_val/`. Precision@10 by manual count still open; the notes below are a first visual impression of 7 queries, not a measurement.

- Matching recall LiDAR → own DOP on val: r@1 0.0076, r@10 0.059, median rank 869 (training log for the same epoch: 0.0087 / 0.059 / 868; small difference probably from bf16 on another GPU, not checked).
- **forest, lake:** all three variants return almost only correct patches. LiDAR finds water although it cannot see it: water patches have few or no points (class 9 dropped), and the encoder has learned that.
- **solar park:** the val area seems to contain no ground-mounted solar park; all variants return halls with PV on the roof. LiDAR ranks the PV halls even higher than DOP (5 of the first 5), although the panels are hardly visible in a point cloud (roof geometry?).
- **wind turbine:** DOP finds turbines (shadow and tower visible) in most of the top 10; LiDAR in about half and puts PV halls at ranks 7–9; combined is close to DOP.
- **industrial building, parking lot:** LiDAR returns more large halls and paved yards than DOP; DOP has several misses (meadow, forest) for "parking lot".
- **church:** all variants return pitched red-roof houses; unclear whether the val area contains a church at all.
- Queries whose object does not occur in the val area cannot be scored fairly; check this before computing precision@10.
- **Why the DOP row looks worse than in the backbone comparison (2026-11-29):** `data/embeddings/compare/` searched all 73,898 Dülmen patches, the evaluation only the 8,284 val patches (≈ 10 % of the area). Checked for 5 queries: the evaluation's DOP top 10 is exactly the full GeoRSCLIP ranking restricted to val (no bug), but almost none of the full top 10 lies in val. Rank of the best val patch in the full ranking: solar park 52, wind turbine 10, church 20, forest 50, parking lot 390. The full-Dülmen top 10 of solar park is 5 test + 5 train, of forest 10 train. So the val search shows what GeoRSCLIP ranks around 50–400 in all of Dülmen. The comparison of the three variants stays fair (same patches), but absolute precision@10 on val is low for rare objects; the meaningful numbers come from the test split.

## 2026-11-28 – First full training run `dl_v1` (#22)
`pipeline/03_finetune/train.py --run-name dl_v1 --epochs 15 --batch-size 16 --workers 8`; RTX 3060 Ti (8 GB), torch 2.15.0+cu132, bf16, no augmentation, head lr 1e-4, backbone lr 2e-5, epoch 0 head only, cosine schedule. 50,020 train / 8,284 val patches. Duration about 4.5 h (epoch 0: 11 min, full epochs 15 min + 2 min validation, about 55 patches/s; peak GPU memory about 4.5 GB). Folder `data/models/dl_v1/` (`best.pt` = epoch 9).

| Epoch | Train loss | Val loss | Val cos | r@1 | r@5 | r@10 | Median rank |
|---|---|---|---|---|---|---|---|
| mean-vector reference | | 0.164 | 0.914 | 0.0001 (chance) | 0.0006 | 0.0012 | ≈ 4,142 |
| 0 (head only, backbone frozen) | 0.166 | 0.142 | 0.927 | 0.002 | 0.014 | 0.023 | 1,155 |
| 1 | 0.106 | 0.107 | 0.945 | 0.003 | 0.020 | 0.035 | 1,024 |
| 4 | 0.096 | 0.105 | 0.946 | 0.006 | 0.032 | 0.048 | 913 |
| 7 | 0.093 | 0.101 | 0.948 | 0.008 | 0.037 | 0.057 | 911 |
| **9 (best.pt)** | 0.091 | 0.102 | 0.948 | **0.009** | 0.038 | 0.059 | 868 |
| 14 (last) | 0.089 | 0.101 | 0.948 | 0.008 | 0.042 | 0.063 | 847 |

- **The encoder learns:** val loss 0.101 vs. 0.164 for the mean vector, i.e. about 39 % of the patch-specific part of the target (the deviation from the mean) is reproduced. Recall@1 is about 70× chance, recall@10 about 50× chance; the own DOP vector is in the top 10 % (median rank ≈ 850 of 8,284).
- **Fine-tuning matters:** the head on frozen pretrained features (epoch 0) reaches val loss 0.142; fine-tuning the backbone brings it to 0.101.
- **Plateau from about epoch 7**, while train loss keeps falling slowly (0.093 → 0.089): mild overfitting, no collapse. More epochs with this setup would not help.
- **Matching recall@1 is low in absolute terms.** Likely reasons (interpretation, not checked): many val patches look alike (fields, forest) and have almost the same DOP vector, so the exact own patch is hard to single out; and part of the DOP embedding encodes colour and texture (crop state, roof colour, shadows) that the point cloud does not contain. Whether the embeddings are useful for **text search** is not answered by these metrics: next step is text queries on the val area, LiDAR vs. DOP.
- Model selection by r@1 is noisy at this level (0.0087 vs. 0.0080 = 6 patches); val loss and r@10 point to epochs 7–14 as about equal.

## 2026-11-27 – Training script test runs on the laptop (#22, not a training result)
Script `pipeline/03_finetune/train.py` with `dataset.py`; MX550, bf16, only 64–512 train patches, 2–4 epochs. Purpose: check that the loop, validation, checkpoints and resume work. The metrics of these tiny runs say nothing about the model.

- **Mean-vector reference** (always predict the mean train target), all val patches: loss |y − t|² = 0.164, cosine 0.914. The GeoRSCLIP DOP vectors share a large common direction, so a high cosine to the own target is reached without learning anything about the patch. Only val loss below about 0.16 and matching recall@k above chance show real learning.
- **New head:** the backbone features have a norm of about 190 (mean over 16 val patches). A plain randomly initialised linear head started with loss 14 (zero vector = 1.0). Now LayerNorm(512) → Linear(512, 1024) with the linear layer initialised to zero: the loss starts at exactly 1.0.
- **Head learning rate:** 1e-3 made the loss jump from 1.0 to 3.4 in the first head-only epoch; 1e-4 and 3e-5 decrease steadily. Defaults now: head 1e-4, backbone 2e-5, first epoch head only, cosine schedule with 1 epoch warmup (starting values, not tuned).
- **Speed on the MX550, batch 4–8:** about 12 patches/s with frozen backbone, about 3 patches/s with full fine-tuning (≈ 4.5 h per epoch of 50,020 patches): the laptop is only for tests, training runs on the training PC.
- With 512 train patches the model overfits within 2 epochs (train loss 0.10, val 0.195 > mean-vector reference 0.179), as expected.

## 2026-11-27 – Point arrays with height above ground for all patches (#10, #12)
Script `pipeline/02_preprocess/make_patch_points.py`: per tile PDAL `filters.hag_nn` (ground = class 2) on the whole tile, classes 18, 9 and 26 dropped, points assigned to the 50 m patches, stored per tile as `.npy` (x, y relative to the patch centre and HAG as float16, intensity, class), random order inside each patch. Index `data/processed/patch_points/index.parquet` (start, count, HAG range, split). 15–25 s per tile, 3 workers.

- All 73,898 patches of the index, 2.06 billion points, 18 GB. Median 22,739 points per patch.
- Sparse patches: 17 without any point, 39 below 1,000, 77 below 4,096, 132 below 10,000. The ones below 1,000 cluster in tiles `386_5747` (18) and `377_5742` (13), the tiles with many class-9 points; probably water bodies (not checked against the DOP). Split of the < 1,000 patches: 20 train, 19 test.
- HAG: −6.4 m to 113.2 m. 122,359 points (0.006 %) in 3,851 patches lie more than 0.5 m below ground; in the town tile `381_5743` 99 % of them are class 24 (basement), i.e. real below-ground points. Kept.
- Check: wind turbine patch `32_378_5749_05_06` has the same 23,178 points as in the earlier test cut for the smoke test (one-off script with a 20 m HAG buffer, not kept).
- Proposal: skip patches with < 1,000 points in training and evaluation (39 patches); fill patches with 1,000–10,000 points by repeating points.

## 2026-11-27 – OpenShape PointBERT bigG smoke test on 6 ALS patches
Setup (one-off test script and notebook, not kept in the repo; the same patches are now in `data/processed/patch_points/`): 6 patches, all points, HAG with PDAL `filters.hag_nn`, noise and classes 9/26 dropped, fed to the OpenShape loader (`openshape.load_pc_encoder`, dgl replaced by a PyTorch FPS). Run locally on the MX550 (torch 2.15.0+cu132), RGB = 0.4, 10,000 random points, layout (B, 6, N), z up.

- **Loading works** on current PyTorch: loader from `OpenShape/openshape-demo-support`, dgl replaced by a PyTorch farthest point sampler stub, no `weights_only` workaround needed. 32.3 M parameters, output 1280-dim, finite.
- **HAG check:** 12 points below −0.5 m (church patch, down to −2.6 m), otherwise clean.
- **Sample stability** (cosine between two random 10,000-point samples of the same patch): 0.95–1.00. Lowest for the wind turbine (demo scaling 0.955, fixed scaling 0.978): with random sampling the few rotor points change from sample to sample, and the demo scaling (divide by the max radius) depends on them.
- **Separation** (cosine between different patches, off-diagonal mean / min): demo 0.53 / 0.34, fixed 25 m 0.57 / 0.37, fixed 25 m with z centred 0.56 / 0.39. The pretrained features do separate the patch types (clearly below the sample stability). Church and forest are close (0.68–0.75), the two flat ground-only patches are identical (1.00).
- **Scaling choice:** the three variants differ little. Fixed 25 m scale (x, y, HAG / 25 m) is chosen for the patch script, because it keeps absolute heights comparable between patches and is more stable for tall objects.
- **Speed (MX550):** 334 ms per patch at batch 8, peak 1.7 GB → about 7 h for all 73,898 patches. Embedding and training run on the other PC.
- Caveat: 6 patches only; this checks the pipeline, not the retrieval quality.

## 2026-11-27 – Point cloud analysis, all 229 LAZ tiles (#7)
Script: `pipeline/02_preprocess/analyse_laz.py` (every point of every tile read with laspy). Outputs: `data/analysis/laz/` (`tile_stats.csv`, `patch_stats.parquet`, `summary.md`), figures `docs/figures/laz_*.png`.

**Format and CRS (all tiles identical):** LAS 1.2, point format 1, scale 0.01 m, EPSG:25832 + vertical EPSG:7837 (DHHN2016 height), adjusted standard GPS time. Header creation dates 2024-07-15 to 2026-05-11 are processing dates, not flight dates.

**Points and density:**
| | min | median | max |
|---|---|---|---|
| points per tile | 8.1 M | 10.5 M | 19.4 M |
| all points per m² | 8.1 | 10.5 | 19.4 |
| first returns per m² (≈ pulse density) | 5.4 | 8.4 | 9.5 |

Total 2.56 billion points. Median 31.6 % of the points come from multi-return pulses (vegetation). The densest tiles (17–19 pts/m²) have many multiple returns, not more pulses. The December tiles have the lowest pulse density (5.4–7.0 /m²).

**Classes:**
| Class | Meaning (NRW user information 02/2020) | Share |
|---|---|---|
| 2 | ground | 67.7 % |
| 1 | unclassified (vegetation, among others) | 26.2 % |
| 20 | last return not ground (buildings, cars, …) | 5.8 % |
| 26 | synthetic ground | 0.22 % |
| 18 | noise | 0.02 % |
| 9 | **not documented** | 0.02 % |
| 14 | **not documented** | 0.01 % |
| 17 | bridge | 0.01 % |
| 24 | basement | 0.01 % |

- Class 9 and class 26 carry GPS times of **2011-09-14** (older data filled in); for class 9 the 2011 count equals the class 9 count in every tile. Class 14 has 2024 GPS times. Meaning of classes 9 and 14 open (in ASPRS LAS: 9 water, 14 wire conductor; not verified for NRW).

**Flight dates** (GPS time, UTC, without class 9 / 26): 2024-03-09 (134 tiles), 03-10 (15), 03-16 (37), 03-17 (17), 2024-12-01 (26, south-west of the town). 103 tiles contain points from more than one day (strip overlaps). This matches the per-tile metadata (203 tiles 9–17 March, 26 tiles 1 December). Both periods are leaf-off.

**50 m patches inside the boundary (73,898), points without noise:**
- min 1,809, p1 16,904, p5 18,464, median 22,838, p95 54,198, max 110,991
- fewer than 4,096 points: 59 patches (0.08 %), fewer than 8,192: 111 (0.15 %), fewer than 10,000: 125 (0.17 %), mostly in a few tiles (e.g. `386_5747`, `374_5746`; probably water, not checked)
- patches without a ground point: 24
- height range (max z − mean ground z): median 11.2 m, p95 32.2 m, p99 37.4 m, max 116.2 m. 20,976 patches > 20 m, 6,344 > 30 m, 24 > 50 m (wind turbines in `377_5749`/`378_5749`)

**Visualisation** (`laz_tile_32_378_5749.png`, `laz_patch_32_378_5749_05_06.png`): wind turbine patch with 23,178 points, of which only 98 lie more than 10 m above ground (90 of them above 50 m: nacelle and rotor at 100–115 m), almost no points on the tower. A random sample of 4,096 keeps on average about 17 of them, a random sample of 10,000 about 42. Rotor points spread over several neighbouring 50 m patches.

**Consequences for preprocessing:**
- Points per patch: 10,000 (OpenShape PointBERT, provisional encoder choice) means downsampling by about 2.3× (median); 4,096 would be about 5×. Only 125 patches (0.17 %) have fewer than 10,000 points and need padding/duplication.
- Random downsampling drops thin tall structures (wind turbines, masts): use farthest point sampling or keep all points above ground, then sample the rest.
- Use height above ground (HAG), not DHHN2016 heights: absolute heights range from 43 m to 180 m over Dülmen. Normalising z by the patch size (50 m) clips the 24 patches > 50 m; a fixed z-scale (e.g. divide by 50 m without clipping) keeps them.
- Drop classes 18 (noise); keep 9 and 26 out of the training points or flag them, since they are not from 2024.
- 50 m patch size: well sampled (≈ 23k points). Tall objects (turbines, church spires) are cut across patches, as already seen in the feasibility test; this supports testing larger or overlapping patches later.

## 2026-11-24 – Teacher choice: three CLIP models on DOP 2024 (visual)
Setup: 73,898 DOP 2024 crops, prompt "an aerial photo of {query}", top 10 per model and query (`data/embeddings/compare/`). Counts = estimated correct hits out of 10, by eye.

| Query | GeoRSCLIP H/14 | OpenCLIP H/14 | SkyCLIP L/14 |
|---|---|---|---|
| forest, farmland, lake, parking lot, railway tracks, industrial building, playground, soccer pitch | ≈ 10 | ≈ 10 | ≈ 10 |
| solar park | ~6 (rooftop PV mixed in) | 10 | 9 |
| cemetery / graveyard | ~9 / ~9 | ~8 / ~8 | ~6 / ~6 |
| roundabout | ~10 | ~9 | ~6 |
| tennis court | 10 | ~7 | 9 |
| football field | ~6 | ~8 | 10 |
| swimming pool | ~7 | ~9 | ~6 |
| greenhouse | ~9 | ~8 | ~8 |
| allotment gardens | ~6 | ~3 | ~6 |
| construction site | ~8 | ~7 | ~8 |
| power line pylon | ~8 | ~3 | ~7 |
| wind turbine | ~5 | ~2 | ~6 |
| large flat roof | ~9 | 10 | ~3 |
| biogas plant | ~8 | 10 | ~8 |
| church | fails | fails | fails |

- **Decision: GeoRSCLIP ViT-H/14** as teacher: most clean top-10 lists for objects, most consistent between synonyms, best of the three for pylons and wind turbines. OpenCLIP ViT-H/14 is a close second.
- General: flat and shape-based concepts work very well; tall structures stay weak (church fails for all). Similarities lie close together (e.g. 0.27–0.30), so only the ranking is meaningful.
- Expectation for the LiDAR model: shape-based concepts (halls, roundabouts, greenhouses, forest, sports fields) should transfer better than colour-based ones (tennis clay, solar panels).

## 2026-11 – Time gap between LiDAR and DOP 2026 → switch to DOP 2024
- Solarpark Hausdülmen (tile `380_5740`): fully visible in the DOP 2026, but the LiDAR patch contains only ground points (heights within ±0.3 m above ground). GPS time of the LiDAR: 17 March 2024. OSM `start_date` of the solar park: 2025.
- A comparison solar field (tile `382_5745`, "Solarfeld Dülmen") shows panels at about 3 m height in the LiDAR.
- Consequence: pairs of LiDAR 2024 and DOP 2026 can be wrong training pairs (teacher says "solar park", input is a bare field). Decision: DOP 2024 from the historical DOP archive (all 229 tiles available). A pair filter is still planned for the remaining differences.

## 2026-11-14 – Six CLIP models on all Dülmen patches (DOP 2026, qualitative)
Setup: 73,898 DOP crops (50 m, 224 px), prompt "an aerial photo of {query}", top 10 per model and query (`data/embeddings/compare/`, script `pipeline/04_embed/compare_backbones.py`).

| Model | Architecture | Pretraining data | Dim |
|---|---|---|---|
| OpenCLIP | ViT-B/32 (`laion2b_s34b_b79k`) | LAION-2B | 512 |
| OpenCLIP | ViT-H/14 (`laion2b_s32b_b79k`) | LAION-2B | 1024 |
| RemoteCLIP | ViT-L/14 | remote sensing image–text | 768 |
| GeoRSCLIP | ViT-H/14 | RS5M | 1024 |
| SkyCLIP | ViT-L/14 (top30pct) | SkyScript | 768 |
| DOFA-CLIP | ViT-B/16 (SigLIP) | Earth observation | 768 |

Observations (visual inspection, not yet measured):
- **Solar park:** five models return ground-mounted solar parks; RemoteCLIP returns mostly rooftop PV, plus pylons.
- **Wind turbine:** most models find turbines, but mainly through their long shadows; confusion with power pylons and silos.
- **Church:** fails for all six models (large houses with steep roofs).
- Similarity values are only comparable within one model.
- No final teacher choice yet; a quantitative comparison (baseline A with ground truth) is needed.

Note: computed on DOP 2026; to be recomputed on DOP 2024.

## 2026-11-14 – OpenCLIP ViT-B/32 search on all Dülmen patches (DOP 2026, qualitative)
Top 12 per query (`data/embeddings/search/`, script `pipeline/04_embed/search_dop.py`).

| Query | Assessment |
|---|---|
| forest, parking space, roundabout, solar panels | very good (almost all correct) |
| lake, swimming pool | good |
| train station | good for railway tracks |
| houses | plausible |
| terraced house | partial |
| wind turbine | partial (3 turbines and one shadow in the top 9, otherwise pylons, silos) |
| church, graveyard | bad |
| corn maze | unclear (fields with tractor tracks) |

- Similarity values lie close together (about 0.30–0.39): only the ranking is meaningful, no fixed threshold.
- Most "solar panels" hits come from Solarpark Hausdülmen, which is not in the LiDAR 2024 (see above).

## 2026-11 – Feasibility test: CLIP on orthophotos (3 tiles)
Setup: tiles `381_5743` (town centre with church), `378_5749` (wind turbines), `380_5740` (solar park), 1,200 patches of 50 m, DOP 2026 at 224 px, prompt "an aerial photo of {query}". Models: OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`) and RemoteCLIP ViT-B/32. The feasibility notebook and figures are no longer in the repo.

| Query | OpenCLIP B/32 | RemoteCLIP B/32 |
|---|---|---|
| solar park | good | partial |
| forest | good | partial |
| farmland | good | bad |
| flat roof buildings | good | partial |
| terraced houses | partial | bad |
| church | bad | bad |
| wind turbine | bad (shadows only) | bad |

precision@10 against OSM:

| Query | OpenCLIP B/32 | RemoteCLIP B/32 | base rate | OSM-positive patches |
|---|---|---|---|---|
| wind turbine | 0.0 | 0.0 | 0.002 | 3 |
| solar park | 1.0 | 0.4 | 0.045 | 54 |
| church | 0.0 | 0.0 | 0.008 | 10 |

- In the LAZ tiles, the three wind turbines (`378_5749`, up to about 116 m above ground) and the church spire of St. Viktor (`381_5743`, up to about 74 m) are clearly visible.
- Conclusion: CLIP on aerial images works for flat, area-covering concepts and fails for tall vertical structures; the point cloud contains these structures.
- Caveats: only 3 tiles, OSM incomplete, a 50 m patch is smaller than a turbine rotor, 224 px loses detail.
