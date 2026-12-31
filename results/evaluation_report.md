# Evaluation report

Every number below is computed on the held-out test split (games never used for training or tuning) from the saved models, with 95% intervals from resampling whole games.

## Move prediction model

### Rating-Aware

| Model | Top-1 | Top-3 | Log-loss |
|---|---|---|---|
| Stockfish top move | 39.7% | 66.3% | 2.031 |
| Raw Maia2 policy | 53.7% | 81.5% | 1.476 |
| Our model | 54.9% | 82.3% | 1.446 |

Our model minus baseline (95% interval from resampling whole games):

| Baseline | Top-1 | Top-3 | Log-loss |
|---|---|---|---|
| Stockfish top move | +0.1522 [+0.1386, +0.1650] better | +0.1603 [+0.1473, +0.1729] better | -0.5852 [-0.6122, -0.5574] better |
| Raw Maia2 policy | +0.0117 [+0.0055, +0.0182] better | +0.0078 [+0.0025, +0.0130] better | -0.0297 [-0.0405, -0.0205] better |

Moves kept at 1% or more: 6.66 per position on average.

### Rating-Unaware

| Model | Top-1 | Top-3 | Log-loss |
|---|---|---|---|
| Stockfish top move | 39.7% | 66.3% | 2.031 |
| Raw Maia2 policy | 53.4% | 80.6% | 1.518 |
| Our model | 54.1% | 81.5% | 1.477 |

Our model minus baseline (95% interval from resampling whole games):

| Baseline | Top-1 | Top-3 | Log-loss |
|---|---|---|---|
| Stockfish top move | +0.1440 [+0.1297, +0.1580] better | +0.1520 [+0.1394, +0.1650] better | -0.5542 [-0.5805, -0.5277] better |
| Raw Maia2 policy | +0.0067 [+0.0008, +0.0130] better | +0.0083 [+0.0032, +0.0133] better | -0.0404 [-0.0505, -0.0306] better |

Moves kept at 1% or more: 6.86 per position on average.

## Result prediction model (win / draw / loss)

### Rating-Aware

| Slice | n | Metric | Naive | Tuned | Ours | Ours minus naive | Ours minus tuned |
|---|---|---|---|---|---|---|---|
| All test positions | 6,000 | Brier | 0.4207 | 0.4081 | 0.3791 | -0.0416 [-0.0590, -0.0241] better | -0.0290 [-0.0449, -0.0142] better |
| All test positions | 6,000 | Log-loss | 1.2637 | 0.7208 | 0.6510 | -0.6127 [-0.8297, -0.4208] better | -0.0698 [-0.1021, -0.0346] better |
| Endgames | 1,467 | Brier | 0.3912 | 0.3900 | 0.3316 | -0.0596 [-0.0980, -0.0253] better | -0.0584 [-0.0930, -0.0275] better |
| Endgames | 1,467 | Log-loss | 0.9198 | 0.7520 | 0.6180 | -0.3019 [-0.4972, -0.1297] better | -0.1340 [-0.2221, -0.0501] better |
| Balanced positions (|eval| <= 0.5) | 1,114 | Brier | 0.6370 | 0.6367 | 0.5469 | -0.0900 [-0.1442, -0.0404] better | -0.0898 [-0.1432, -0.0398] better |
| Balanced positions (|eval| <= 0.5) | 1,114 | Log-loss | 1.0813 | 1.0812 | 0.8825 | -0.1988 [-0.3065, -0.0953] better | -0.1987 [-0.3063, -0.0938] better |
| Rating gap of 200 or more | 315 | Brier | 0.2540 | 0.2504 | 0.2263 | -0.0278 [-0.1129, +0.0585] not clear | -0.0241 [-0.1007, +0.0622] not clear |
| Rating gap of 200 or more | 315 | Log-loss | 0.9123 | 0.4360 | 0.3762 | -0.5361 [-1.5717, +0.0441] not clear | -0.0598 [-0.1626, +0.0561] not clear |
| Both players rated 2000+ | 384 | Brier | 0.4809 | 0.5055 | 0.3740 | -0.1069 [-0.2584, +0.0141] not clear | -0.1315 [-0.2822, +0.0040] not clear |
| Both players rated 2000+ | 384 | Log-loss | 0.9679 | 0.9435 | 0.6707 | -0.2972 [-0.6068, -0.0478] better | -0.2728 [-0.5668, -0.0255] better |

Calibration on the test split (mean predicted vs observed):

| Outcome | Predicted | Observed |
|---|---|---|
| White win | 51.8% | 49.2% |
| Draw | 4.8% | 7.1% |
| Black win | 43.4% | 43.8% |

### Rating-Unaware

| Slice | n | Metric | Naive | Tuned | Ours | Ours minus naive | Ours minus tuned |
|---|---|---|---|---|---|---|---|
| All test positions | 6,000 | Brier | 0.4207 | 0.4081 | 0.3862 | -0.0344 [-0.0484, -0.0217] better | -0.0219 [-0.0315, -0.0130] better |
| All test positions | 6,000 | Log-loss | 1.2637 | 0.7208 | 0.6618 | -0.6019 [-0.8210, -0.4115] better | -0.0590 [-0.0886, -0.0318] better |
| Endgames | 1,467 | Brier | 0.3912 | 0.3900 | 0.3267 | -0.0645 [-0.1020, -0.0314] better | -0.0633 [-0.0983, -0.0336] better |
| Endgames | 1,467 | Log-loss | 0.9198 | 0.7520 | 0.6158 | -0.3040 [-0.5004, -0.1270] better | -0.1362 [-0.2229, -0.0504] better |
| Balanced positions (|eval| <= 0.5) | 1,114 | Brier | 0.6370 | 0.6367 | 0.5649 | -0.0720 [-0.1093, -0.0353] better | -0.0718 [-0.1104, -0.0346] better |
| Balanced positions (|eval| <= 0.5) | 1,114 | Log-loss | 1.0813 | 1.0812 | 0.9118 | -0.1695 [-0.2555, -0.0849] better | -0.1694 [-0.2544, -0.0846] better |
| Rating gap of 200 or more | 315 | Brier | 0.2540 | 0.2504 | 0.2333 | -0.0207 [-0.0638, +0.0152] not clear | -0.0171 [-0.0351, +0.0017] not clear |
| Rating gap of 200 or more | 315 | Log-loss | 0.9123 | 0.4360 | 0.3830 | -0.5293 [-1.6149, +0.0182] not clear | -0.0530 [-0.0826, -0.0234] better |
| Both players rated 2000+ | 384 | Brier | 0.4809 | 0.5055 | 0.4364 | -0.0445 [-0.1053, +0.0110] not clear | -0.0691 [-0.1182, -0.0222] better |
| Both players rated 2000+ | 384 | Log-loss | 0.9679 | 0.9435 | 0.8021 | -0.1658 [-0.4114, +0.0097] not clear | -0.1414 [-0.2621, -0.0299] better |

Calibration on the test split (mean predicted vs observed):

| Outcome | Predicted | Observed |
|---|---|---|
| White win | 51.0% | 49.2% |
| Draw | 5.1% | 7.1% |
| Black win | 43.9% | 43.8% |

## Acceptance checks

| Check | Result |
|---|---|
| Move test set has at least 5,000 positions (6,000 positions, 512 games) | PASS |
| Move model (Rating-Aware) beats Stockfish top move on top-1, top-3 and log-loss | PASS |
| Move model (Rating-Aware) beats Raw Maia2 policy on top-1, top-3 and log-loss | PASS |
| Move model (Rating-Aware): only moves with at least 1% are kept and each position sums to 100% | PASS |
| Move model (Rating-Unaware) beats Stockfish top move on top-1, top-3 and log-loss | PASS |
| Move model (Rating-Unaware) beats Raw Maia2 policy on top-1, top-3 and log-loss | PASS |
| Move model (Rating-Unaware): only moves with at least 1% are kept and each position sums to 100% | PASS |
| Result model (Rating-Aware) beats the naive sigmoid on Brier overall | PASS |
| Result model (Rating-Aware) beats the naive sigmoid on Log-loss overall | PASS |
| Rating-Aware +200 Elo rule on all 6,000 test positions (P(White) fell 0 times, P(Black) rose 0 times) | PASS |
| Result model (Rating-Unaware) beats the naive sigmoid on Brier overall | PASS |
| Result model (Rating-Unaware) beats the naive sigmoid on Log-loss overall | PASS |
