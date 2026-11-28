# R2 Predictive ML Handoff

Callable, model-agnostic scorer for the Vantara Components capstone. The implementation uses a class-weighted logistic regression because the labelled-failure count is small; the interface is intentionally stable so R4 can replace the model later.

## Data
Synthetic Group 4 data only. Pilot classes: IMM and VMC.

## Setup and run
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python src/train.py
PYTHONPATH=src python src/evaluate.py
pytest -q
```

## Exact scorer command
```bash
PYTHONPATH=src python src/score.py P2-VMC-02 2026-10-15T17:00:00+05:30
```

## Exact API command
```bash
PYTHONPATH=src uvicorn api:app --host 0.0.0.0 --port 8010
curl -X POST http://localhost:8010/score -H 'Content-Type: application/json' -d '{"machine_id":"P2-VMC-02","as_of_time":"2026-10-15T17:00:00+05:30"}'
```

## Python contract
```python
from score import score_machine
result = score_machine(machine_id: str, as_of_time: str | datetime) -> dict
```
Required response fields are defined in `contracts/ml_output.schema.json`.

## Safe behavior
Unknown machines, unsupported classes, insufficient history, stale feeds, excessive invalid/missing data, and model-load errors return a structured non-OK response with null scores. R4 must not treat non-OK as LOW risk.

## Evaluation
Run `src/evaluate.py`. Results are written to `evaluation/metrics.json` and all pilot failures are listed in `evaluation/failure_backtest.csv`. The measured result is not forced to pass the 70% target.

## Files R4 integrates
- `model/model.joblib`
- `model/metadata.json`
- `src/features.py`
- `src/score.py`
- optionally `src/api.py`
- `contracts/ml_output.schema.json`
- `docs/plant2_edge_and_constraints.md`
- `requirements.txt`

## Known limitations
- Only 35 total labelled failures exist, with fewer in the IMM/VMC pilot subset.
- Hourly data limits short-horizon sensitivity.
- Failure-window labels are weak supervision, not direct component-health labels.
- Evaluation is chronological, but results can vary with threshold, horizon and future data.
- Scores support maintenance triage only and do not authorize machine control or safety work.
