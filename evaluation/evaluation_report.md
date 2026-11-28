# R2 Predictive ML Evaluation Report

## Method
- Pilot classes: IMM and VMC.
- Model: class-weighted logistic regression with robust scaling and median imputation.
- Features: 24-hour rolling current value, mean, standard deviation, slope and local z-score for vibration, temperature and spindle/drive load, plus machine-running, stale and missing ratios.
- Label: a row is positive when a labelled failure occurs 24–72 hours later.
- Evaluation: chronological 70/30 split. The alert threshold was selected using training data only. All 23 pilot failure records are retained in `failure_backtest.csv`; final metrics use only the chronological test window.

## Measured results
- Hourly recall: 12.3%
- Hourly precision: 6.9%
- Hourly false-positive rate: 0.7%
- Test failures: 5
- Test failures detected at least 24 hours early: 1
- Test early-detection rate: 20.0%
- Official 70% target met: False

## Interpretation
The measured 24-hour early-detection rate is below the 70% target. The result is reported as measured rather than tuned to pass. The low precision reflects severe class imbalance and overlapping sensor behavior. This version is suitable as a transparent baseline and callable integration component, not as a production-ready predictive model.

## Known limitations
1. Only 23 of the 35 labelled failures belong to IMM/VMC, and only 5 fall in the final chronological test period.
2. Hourly sampling limits detection of short-warning failures.
3. Window labels are weak supervision and assume 24–72 hours is the useful horizon for every failure mode.
4. A single global model may not capture IMM and VMC failure-mode differences.
5. Additional cycles should test per-class/per-failure-mode models, machine baselines, survival methods and calibrated anomaly ensembles without changing the external API.
