# Torch-Forecasting

This is the repository of time series forecasting models modified by Xinze Zhang.

Based on the work of other researchers, this repository is expected to make the codes easy-reading as well as providing more succinct, standard, easy-to-use API that can forecast time series.

## Correction to Table 7 — SFTS results

In Table 7 of [our 2024 paper in *Applied Soft Computing*](https://doi.org/10.1016/j.asoc.2024.111715), the ETO-ESN row incorrectly repeats the ETO-CESN results. We sincerely apologize for this error and any confusion it caused.

**[Read the full Table 7 correction](corrections/table7/README.md)** for the corrected table, archived results, a screenshot of Table 6.6 from Xinze Zhang’s doctoral thesis, and instructions for verifying the scores.

We recalculated the following means and sample standard deviations from the original predictions saved in December 2022. **No new experiments were run.**

| Corrected row | MAPE | SMAPE | RMSE |
|---|---:|---:|---:|
| ETO-ESN | 7.72E-02 (7.40E-04) | 3.95E-02 (4.45E-04) | 3.94E-02 (4.27E-04) |

The December 21, 2022 evaluation records already show different mean SMAPE values for [ETO-ESN](corrections/table7/archive/summary/h1.pesn.eval.log) (0.03952) and [ETO-CESN](corrections/table7/archive/summary/h1.pces.eval.log) (0.03933) across 15 runs each. The other four rows are unchanged.

## Note

The selected dataset and the parameters of the selected models are defined in the `exp/**` folder. 
E.g., the experiment on the PM2.5 dataset with ESN model can be conducted by:
```
python exp/eto/pm.py -model esn
```

Due to repository size limitations, the complete experimental logs, model checkpoints, and prediction files are maintained separately. Selected historical evaluation records and per-run results supporting the correction to Table 7 are available in the [correction folder](corrections/table7/README.md).

For additional experimental materials, please contact the [repository contributor](mailto:xinze@hust.edu.cn).

### Related Works
#### DeepAR

`DeepAR` ([Paper](https://arxiv.org/abs/1704.04110)) is a pytorch-based modification of the implementation in [TimeSeries](https://github.com/zhykoties/TimeSeries).

#### CLSTM

`CLSTM` ([Paper](https://arxiv.org/abs/1903.02540))is a pytorch-based modification of the implementation in [ConvRNN](https://github.com/KurochkinAlexey/ConvRNN).

#### MSVR

`MSVR` ([Paper](https://www.sciencedirect.com/science/article/abs/pii/S092523121300917X)) is a numpy-based implementation by our work in [MSVR](https://github.com/Analytics-for-Forecasting/msvr).

## Acknowledgement

- This work was done under the direction of our supervisor Prof. Yukun Bao.
