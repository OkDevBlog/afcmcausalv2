# AFCM (Adaptive Fractal Cognitive Matrix) — Professional Reference Implementation

This repository provides a **research-grade, professional** implementation skeleton of the
**Adaptive Fractal Cognitive Matrix (AFCM)** as discussed:
- **Vector state** per node (semantic field)
- **Short/Long memory consolidation**
- **Liquid topology** (add/remove edges at inference time)
- **Energy-based structural decisions** (ΔE tests)
- **Fractal aggregation** (meta-nodes)
- **Explainability hooks** (influence tracing + cluster/meta lineage)
- **Experiment scripts** for the 3 key claims (one-shot, bridge discovery, compositionality)

> ⚠️ AFCM is a *paradigm*; there is no single “final” form. This implementation is designed to be:
> - reproducible
> - debuggable
> - extensible
> - strong enough to run real experiments

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Run a simple demo:
```bash
python -m afcm.demo
```

Run Experiment 1 (one-shot binding):
```bash
python -m experiments.exp1_one_shot --seed 7
```

## Project structure

- `afcm/` core library
  - `engine.py` main AFCM loop
  - `energy.py` energy functional + ΔE
  - `topology.py` graph & budgeted pruning
  - `resonance.py` resonance & cluster detection
  - `plasticity.py` weight + structure updates
  - `fractal.py` meta-node creation
  - `explain.py` influence tracing & path extraction
  - `config.py` dataclass config + presets
- `experiments/` runnable experiments
- `tests/` unit tests (pytest)

## Notes on "professional" usage

- Keep `edge_budget` tight to avoid graph explosion.
- Start with `d=32` or `64`.
- Use `--steps` 10–20 for most toy problems.
- For research: log `energy`, `edge_churn`, `stable_steps`, `meta_nodes`, and accuracy.

## License
MIT

## Causal Reasoning API (FastAPI)

Run the API:
```bash
pip install -r requirements.txt
uvicorn afcm.api:app --host 0.0.0.0 --port 8000 --reload
```

Health:
- GET `http://localhost:8000/health`

Ingest an event:
- POST `http://localhost:8000/ingest_event`

Example JSON:
```json
{
  "event_id": "e-1",
  "context": "student_session_77",
  "facts": [
    {"key": "topic", "value": "acceleration"},
    {"key": "mistake", "value": "confused_speed_with_acceleration"},
    {"key": "question_type", "value": "conceptual"}
  ],
  "signals": {"confidence": 0.35, "surprise": 0.82, "severity": 0.6}
}
```

Infer causes (from last ingested if no body provided):
- POST `http://localhost:8000/infer_causes`


**Note:** API responses sanitize NumPy types to JSON-safe Python values to avoid Pydantic serialization errors.
