# Claude9 Cluster Intelligence System — Modular Edition

This is the modularized version of the original single-file Streamlit application.
The dashboard, simulation, AI models, guarded autoscaling, rollback, recovery,
heartbeats, and audit logging are preserved while responsibilities are separated
into focused files.

## Project files

- `app.py` — application entry point and cycle orchestration
- `config.py` — paths, page settings, safety limits, and constants
- `models.py` — XGBoost, Isolation Forest, and the risk decision engine
- `simulator.py` — synthetic workload and metric generation
- `cluster.py` — node health, heartbeats, workload distribution, and scaling primitives
- `recovery.py` — disk persistence, snapshots, and rollback
- `state.py` — Streamlit state initialization and guarded scaling transactions
- `dashboard.py` — sidebar, controls, tabs, charts, tables, and logs
- `utils.py` — timestamps and audit-log helper
- `recovery_state.json` — persisted cluster state

## Installation

Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
```

## Start the dashboard

```bash
python -m streamlit run app.py
```

The application opens in your browser. Keep all files in this folder together,
especially `recovery_state.json`, because the recovery module resolves it relative
to the project directory.
