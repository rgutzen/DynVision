Runs: {'base': [0, 1, 2], 'c': [0, 1, 2], 'cs2all': [0, 1, 2]} 

| Model | val acc, whole split (seeds) | acc_last | train loss_ce, last row (seeds) | stopped | steps/h |
|---|---|---|---|---|---|
| baseline (eimode=none) | 0.455 ± 0.052 (0.486, 0.395, 0.485) | 0.456 | 1.54, 1.65, 1.53 | 0/3 | 1594, 1369, 1691 |
| eimode=c | 0.185 ± 0.088 (0.200, 0.091, 0.264) | 0.186 | 2.25, 2.30, 2.07 | 0/3 | 847, 798, 897 |
| eimode=c, supralin=2, taumode=all | 0.116 ± 0.007 (0.111, 0.111, 0.124) | 0.112 | 4952664064.00, 45948252160.00, 15766053888.00 | 0/3 | 1143, 1347, 2667 |

Training loss_ce (seed mean) at steps 100/300/500/700:

- baseline (eimode=none): 2.15 / 1.96 / 1.84 / 1.59
- eimode=c: 2.30 / 2.28 / 2.19 / 2.17
- eimode=c, supralin=2, taumode=all: 29516242807.47 / 20379052441.60 / 20899573026.13 / 19095302712.89

Gradient health (train rows; seed means):

| Model | non-finite g rows | median g.total, first 10% | median g.total, last 30% | V1_L23 / IT_L23 FF grad norm, last 30% |
|---|---|---|---|---|
| baseline (eimode=none) | 0 | 1.305 | 3.784 | 1.75 |
| eimode=c | 0 | 0.213 | 1.163 | 1.87 |
| eimode=c, supralin=2, taumode=all | 0 | 6236914899632.503 | 4203458939260.943 | 44.68 |

Squared-gradient share per group, last 30% of the run (seed mean):

| Model | ff | recurrence | fb into E | fb into I | E->I | inhib (I->E) | skip | classifier |
|---|---|---|---|---|---|---|---|---|
| baseline (eimode=none) | 0.545 | 0.014 | 0.030 | 0.000 | 0.000 | 0.000 | 0.047 | 0.365 |
| eimode=c | 0.093 | 0.015 | 0.001 | 0.000 | 0.019 | 0.036 | 0.011 | 0.825 |
| eimode=c, supralin=2, taumode=all | 0.014 | 0.000 | 0.000 | 0.000 | 0.000 | 0.005 | 0.000 | 0.981 |

Silent / runaway fraction per population, whole val split at step 700 (seed mean):

| Model | V1_L4 | V1_L23 | V1_L56 | V2_L4 | V2_L23 | V2_L56 | V4_L4 | V4_L23 | V4_L56 | IT_L4 | IT_L23 | IT_L56 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (eimode=none) | 0.36/0.00 | 0.42/0.00 | 0.52/0.00 | 0.67/0.00 | 0.41/0.00 | 0.72/0.00 | 0.85/0.00 | 0.38/0.00 | 0.72/0.00 | 0.63/0.00 | 0.46/0.00 | 0.79/0.00 |
| eimode=c | 0.41/0.00 | 0.03/0.00 | 0.15/0.00 | 0.00/0.00 | 0.06/0.00 | 0.48/0.00 | 0.02/0.00 | 0.25/0.00 | 0.42/0.00 | 0.05/0.00 | 0.19/0.00 | 0.09/0.00 |
| eimode=c, supralin=2, taumode=all | 0.38/0.01 | 0.00/0.01 | 0.21/0.20 | 0.02/0.14 | 0.17/0.18 | 0.31/0.49 | 0.04/0.35 | 0.06/0.49 | 0.20/0.70 | 0.08/0.76 | 0.06/0.81 | 0.10/0.85 |
| eimode=c, I partners | 0.00/0.00 | 0.00/0.00 | 0.27/0.00 | 0.00/0.00 | 0.00/0.00 | 0.08/0.00 | 0.00/0.00 | 0.00/0.00 | 0.04/0.00 | 0.00/0.00 | 0.00/0.00 | 0.23/0.00 |
| eimode=c, supralin=2, taumode=all, I partners | 0.00/0.83 | 0.00/0.82 | 0.25/0.60 | 0.00/0.74 | 0.00/0.85 | 0.14/0.83 | 0.00/0.93 | 0.00/0.91 | 0.07/0.86 | 0.00/0.91 | 0.00/0.90 | 0.00/0.89 |

Silent share, train batch: step 1 and last step, E populations (seed mean):

- baseline (eimode=none): step 1 V1_L4 0.38, V1_L23 0.37, V1_L56 0.44, V2_L4 0.44, V2_L23 0.30, V2_L56 0.49, V4_L4 0.50, V4_L23 0.30, V4_L56 0.57, IT_L4 0.44, IT_L23 0.36, IT_L56 0.50
  last: V1_L4 0.36, V1_L23 0.43, V1_L56 0.53, V2_L4 0.66, V2_L23 0.42, V2_L56 0.72, V4_L4 0.85, V4_L23 0.38, V4_L56 0.72, IT_L4 0.63, IT_L23 0.46, IT_L56 0.80
- eimode=c: step 1 V1_L4 0.38, V1_L23 0.00, V1_L56 0.00, V2_L4 0.00, V2_L23 0.00, V2_L56 0.00, V4_L4 0.00, V4_L23 0.00, V4_L56 0.00, IT_L4 0.00, IT_L23 0.00, IT_L56 0.00
  last: V1_L4 0.39, V1_L23 0.03, V1_L56 0.15, V2_L4 0.00, V2_L23 0.05, V2_L56 0.48, V4_L4 0.02, V4_L23 0.25, V4_L56 0.41, IT_L4 0.03, IT_L23 0.18, IT_L56 0.06
- eimode=c, supralin=2, taumode=all: step 1 V1_L4 0.24, V1_L23 0.00, V1_L56 0.00, V2_L4 0.00, V2_L23 0.00, V2_L56 0.00, V4_L4 0.00, V4_L23 0.00, V4_L56 0.00, IT_L4 0.00, IT_L23 0.00, IT_L56 0.00
  last: V1_L4 0.37, V1_L23 0.00, V1_L56 0.22, V2_L4 0.02, V2_L23 0.16, V2_L56 0.29, V4_L4 0.04, V4_L23 0.08, V4_L56 0.19, IT_L4 0.07, IT_L23 0.04, IT_L56 0.08

Surround suppression, SSI of the population curve (seed mean; FB on / FB off):

| Model | V1_L4 | V1_L23 | V1_L56 | V2_L4 | V2_L23 | V2_L56 | V4_L4 | V4_L23 | V4_L56 | IT_L4 | IT_L23 | IT_L56 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (eimode=none) | 0.03/0.03 | 0.03/0.01 | 0.04/0.01 | 0.00/0.00 | 0.02/0.01 | 0.01/0.01 | 0.13/0.12 | 0.17/0.14 | 0.19/0.17 | 0.01/0.01 | 0.02/0.02 | 0.13/0.11 |
| eimode=c | 0.01/0.01 | 0.12/0.12 | 0.17/0.18 | 0.10/0.10 | 0.34/0.34 | 0.46/0.47 | 0.39/0.39 | 0.53/0.53 | 0.29/0.30 | 0.32/0.32 | 0.00/0.00 | 0.00/0.00 |
| eimode=c, supralin=2, taumode=all | 0.47/0.81 | 0.58/0.62 | 0.03/0.63 | 0.48/0.64 | 0.52/0.60 | 0.17/0.63 | 0.23/0.25 | 0.18/0.18 | 0.04/0.13 | 0.18/0.17 | 0.01/0.02 | 0.00/0.00 |

Per-channel mean SSI (FB on), seed mean:

- baseline (eimode=none): V1_L4 0.05, V1_L23 0.12, V1_L56 0.15, V2_L4 0.24, V2_L23 0.19, V2_L56 0.23, V4_L4 0.41, V4_L23 0.30, V4_L56 0.24, IT_L4 0.19, IT_L23 0.14, IT_L56 0.17
- eimode=c: V1_L4 0.11, V1_L23 0.20, V1_L56 0.29, V2_L4 0.12, V2_L23 0.36, V2_L56 0.34, V4_L4 0.34, V4_L23 0.48, V4_L56 0.26, IT_L4 0.36, IT_L23 0.00, IT_L56 0.00
- eimode=c, supralin=2, taumode=all: V1_L4 0.47, V1_L23 0.79, V1_L56 0.06, V2_L4 0.50, V2_L23 0.55, V2_L56 0.35, V4_L4 0.37, V4_L23 0.19, V4_L56 0.09, IT_L4 0.20, IT_L23 0.07, IT_L56 0.00
