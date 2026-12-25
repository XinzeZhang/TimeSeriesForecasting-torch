# Corrected Table 7 — SFTS forecasting results

In [Zhang et al., *Applied Soft Computing* 161 (2024), 111715](https://doi.org/10.1016/j.asoc.2024.111715), Table 7 on page 11 repeats the ETO-CESN scores in the ETO-ESN row. We take responsibility for this error and sincerely apologize to our readers for the confusion it caused. **Only the ETO-ESN row changes.**

Each entry gives the mean across 15 runs, with the sample standard deviation in parentheses. The lowest mean in each column appears in bold.

| Method | Candidate architectures | MAPE | SMAPE | RMSE |
|---|---|---:|---:|---:|
| ETO-ESN | ESN | 7.72E-02 (7.40E-04) | 3.95E-02 (4.45E-04) | 3.94E-02 (4.27E-04) |
| ETO-CNN | CNN | 8.75E-02 (1.45E-03) | 4.44E-02 (7.23E-04) | 4.42E-02 (6.42E-04) |
| ETO-CESN | CESN | 7.69E-02 (3.52E-04) | 3.93E-02 (2.27E-04) | 3.92E-02 (2.12E-04) |
| ETO-ESCN | ESCN | 7.54E-02 (7.55E-04) | 3.86E-02 (4.23E-04) | 3.81E-02 (4.27E-04) |
| ETO-CCESN | ESN, CNN, CESN, ESCN | **6.69E-02** (1.39E-03) | **3.27E-02** (7.98E-04) | **3.36E-02** (6.92E-04) |

[LaTeX table](table7.tex) · [Per-run scores](table7_scores.csv) · [Verification script](verify_table7.py)

ETO-CESN has lower mean errors than ETO-ESN on all three metrics. ETO-CCESN remains first overall, and ETO-ESCN remains first among the single-architecture variants.

## Evidence from the original experiments

We recalculated the scores from the targets and predictions saved in 2022. **No new experiments were run.**

- The [evaluation records dated December 21, 2022](archive/runs/) list IDs 0–14 for each method. The [ETO-ESN summary](archive/summary/h1.pesn.eval.log) gives mean SMAPE and NRMSE of 0.03952 and 0.1729. The [ETO-CESN summary](archive/summary/h1.pces.eval.log) gives 0.03933 and 0.1718.
- All 75 prediction files used in Table 7 match their copies in the **December 27, 2022 archive** by SHA-256. For every paired ESN and CESN run, the targets were identical and the forecasts differed. The score CSV records each prediction file’s hash and the modification time stored in the archive.
- The [original results CSV](archive/pa.arch.csv) was committed to the authors’ research repository on December 30, 2022 (UTC+8). It preserves the SMAPE and NRMSE means for all five methods.

The historical experiment identifier `pa` refers to the SFTS architecture ablation study using Santa Fe time series D, with a lag order of 180 and a one-step forecasting horizon. In the CSV below, `pesn` denotes ETO-ESN and `pces` denotes ETO-CESN. The other labels are `pcnn` (ETO-CNN), `pesc` (ETO-ESCN) and `peto` (ETO-CCESN).

![Git shows commit 09b43df adding pa.arch.csv on December 30, 2022. The SMAPE means are 3.952e-02 for pesn and 3.933e-02 for pces.](archive/pa-arch-git.png)

[Open the Git history screenshot (PNG)](archive/pa-arch-git.png)

We captured this screenshot while preparing the correction. Git marks `pa.arch.csv` as added (`A`) in commit `09b43df`. The SHA-256 checksum at the bottom matches the [checksum for the released CSV](SHA256SUMS.txt).

## Table 6.6 in Xinze Zhang’s doctoral thesis

Xinze Zhang received his PhD from Huazhong University of Science and Technology in 2023. Table 6.6 on page 121 of the archived April 2023 thesis draft shows distinct results for ETO-ESN and ETO-CES. The 2024 journal article calls the latter ETO-CESN. At Table 7’s precision, the mean SMAPE values for ETO-ESN and ETO-CESN round to **3.95E-02** and **3.93E-02**, respectively.

![Thesis Table 6.6. ETO-ESN has mean SMAPE 0.03952 and NRMSE 0.1729. ETO-CES has mean SMAPE 0.03933 and NRMSE 0.1718.](archive/thesis-table-6-6.png)

[Open Table 6.6 from the doctoral thesis (PNG)](archive/thesis-table-6-6.png)

Xinze Zhang, *基于随机映射的时间序列深度学习预测建模技术*, doctoral thesis, Huazhong University of Science and Technology, Chapter 6, Table 6.6. [View the thesis record on CNKI](https://kns.cnki.net/kcms2/article/abstract?v=EGWHCHCdhfdaUU2T6NdJATDykzJxTEzsB5P7VbJoe-AICGWA1GJnk6utsY8iBrZy8Hd_cPB5fIPM6_R8nbedLyNLqId5Tv-F9Glxlsr0BrhVha4lOf2cfo8yYIN_XgJRgG5UE7TJfzuqz9aVWzfjsaajbuzNYq3MjyzRBpLYA30q70qpuXpLebCN31ZzzJ7w).

The thesis also uses ETO-ESC for ETO-ESCN and ETO-SDNN for ETO-CCESN. All ten SMAPE and NRMSE means in the screenshot agree with the [December 2022 results](archive/pa.arch.csv) and with the recalculated means at the precision shown. Table 6.6 reports only those two means per method. We calculated MAPE, RMSE and the sample standard deviations directly from the archived per-run predictions.

## Reproduce the table

From the repository root, run this command with Python 3.10 or later.

```sh
python3 corrections/table7/verify_table7.py
```

The [per-run CSV](table7_scores.csv) contains the 15 runs per method listed in the December 2022 evaluation records (IDs 0–14), for 75 runs in total. The script uses the Python standard library to check the [file hashes](SHA256SUMS.txt) and compare each run’s ID, SMAPE and NRMSE with those records. It reproduces Table 7 from the unrounded scores, rounding only after computing the mean and sample standard deviation.

The raw arrays are separate from this release. To check them with NumPy, place files `0.npy` through `14.npy` in a directory for each method, such as `DIR/ETO-ESN/`. The following command verifies the SHA-256 hashes of all 75 files and recalculates all four metrics from the 19,964 one-step forecasts in each file.

```sh
python3 corrections/table7/verify_table7.py --arrays DIR
```
