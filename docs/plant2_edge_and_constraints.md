# Plant 2 edge assumptions and architecture constraints

1. Plant 2 scoring runs locally from the edge Historian endpoint and a read-only copy of `model.joblib`.
2. The edge runtime needs the latest 72 hours of readings; at least 12 readings are required, while features use a 24-hour window.
3. No cloud, LLM or RAG dependency is required to calculate the ML score.
4. During cloud loss, local scoring and local alerts continue. Score events are queued durably with `machine_id`, `as_of_time`, `model_version`, score and data-quality status.
5. On reconnect, R4 must revalidate timestamps, deduplicate by `(machine_id, as_of_time, model_version)`, and preserve the original event time.
6. A stale or data-quality failure returns an explicit non-OK state; R4 must not convert it into LOW risk.
7. The model is validated only for IMM and VMC. Other classes return `OUT_OF_SCOPE`.
8. The scorer is read-only and must never connect to PLC control paths or perform enterprise writes.
9. R4 should call the scorer through an adapter so the model artifact can be replaced without changing orchestration.
