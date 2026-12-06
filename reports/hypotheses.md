# Hypotheses and decision rules

Written and committed together with `configs/frozen.yaml`, before any out-of-sample forecast exists. The out-of-sample period starts on 2015-01-02. Anything changed after this commit is labelled post-hoc in the final report, with the result before and after.

## What is fixed

- **Models, features, hyperparameters, refit schedules**: `configs/frozen.yaml` (one hash per model). LightGBM is re-tuned at the 2018, 2021 and 2024 refits with the frozen search settings, each time on data known at that refit date only.
- **Primary comparison**: the primary variance proxy (overnight gap plus Garman-Klass), QLIKE loss, all 31 series pooled, the whole out-of-sample period.
- **Primary test**: the panel Diebold-Mariano test on the daily cross-sectional mean of the QLIKE differential, Newey-West (Bartlett) variance with 10 lags, Harvey-Leybourne-Newbold correction, two-sided, 5% level. The same test with 5 lags is reported beside it. Tests are two-sided although H1 and H3 state a direction, so a significantly worse model is reported as such. In simulations of overlapping-window differentials this test rejects a true null somewhat more often than 5% (about 7%), so a p-value just under 0.05 is weak evidence (D-026).
- **Three primary tests, one per hypothesis.** The tables contain a few hundred other tests; they are exploratory, their p-values are not adjusted for multiplicity, and none of them decides a hypothesis.
- **Everything else is secondary**: MSE (on the variance scale it is dominated by the most volatile names and days), the squared-return proxy (robustness only), the model confidence set, Mincer-Zarnowitz regressions (levels and logs), per-ticker tests, sub-periods, the non-overlapping sample, the VIX-lag and rolling-window variants, ablations, and the LSTM. Secondary results are reported in full and are not used to change a verdict below.

## H1: pooled LightGBM beats log-HAR

*Statement.* LGBM-log (`lgbm_log`) has lower mean QLIKE than per-ticker log-HAR (`loghar`).

*Verdict.*
- **Supported** if the mean QLIKE differential (`lgbm_log` minus `loghar`) is negative and the primary test rejects equality.
- **Contradicted** if it is positive and the test rejects.
- **Not supported** otherwise (no detectable difference).

Table: `reports/tables/oos_dm_panel.csv`, row `model = lgbm_log, other = loghar, loss = qlike, lag = 10, target_proxy = gk`.

## H2: the gain shrinks or disappears against HAR-X

*Statement.* Once the benchmark also sees VIX (`harx`), the gain of LGBM-log is smaller than against log-HAR, or gone.

*Verdict.* Let $g_1$ be the relative QLIKE gain of `lgbm_log` over `loghar` and $g_2$ its gain over `harx` (column `rel_diff`, sign reversed).
- **Supported (disappears)** if the primary test of `lgbm_log` against `harx` does not reject, or rejects in favour of `harx`.
- **Supported (shrinks)** if that test rejects in favour of `lgbm_log` but $g_2<g_1$. Because `harx` against `loghar` is itself tested in the same table, $g_2<g_1$ is equivalent to `harx` having lower mean QLIKE than `loghar`; that test is reported.
- **Not supported** if $g_2\ge g_1$.

H2 is only meaningful if H1 is supported or the differential is at least negative; if LGBM-log is no better than log-HAR, H2 is reported as not applicable.

## H3: the gain is concentrated in high-volatility regimes

*Statement.* The QLIKE gain of LGBM-log over log-HAR is larger on days when VIX at the forecast origin is above the median of all earlier calendar years ("high") than on the other days ("low").

*Verdict.* From the regression of the daily differential on regime dummies with a Newey-West covariance (10 lags):
- **Supported** if the contrast (mean differential on high days minus mean differential on low days) is negative and its two-sided test rejects at 5%.
- **Contradicted** if the contrast is positive and the test rejects.
- **Not supported** otherwise.

Table: `reports/tables/oos_regime_dm.csv`, rows `model = lgbm_log, other = loghar, loss = qlike, target_proxy = gk`, group `high-minus-low`.

The differential is in QLIKE units, which are scale-free, so a larger gain on high days is not a mechanical effect of larger variances.

## What a negative result means

"LightGBM does not beat log-HAR" and "it beats log-HAR but not HAR-X" are both acceptable outcomes and will be reported as such. On the validation window (2013-2014), where the hyperparameters were tuned, LGBM-log was 11% below log-HAR and 4% below HAR-X on QLIKE; those numbers are in-sample with respect to tuning and are not evidence for H1.

## Leakage alarms

Before any out-of-sample number is reported: a log-scale $R^2$ above 0.9, a QLIKE more than 20% below log-HAR, or a shuffled-target model that is not worse than RM22, is treated as a leak until explained.
