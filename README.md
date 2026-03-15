# ADK Travel Planner (Staff‑Level) — Multi‑Agent, Config‑Driven, Local & Evaluable

A production‑oriented **multi‑agent travel planning system** built with **Google ADK**.

## Features
- ✅ Router pattern: itinerary planning vs weather vs lodging vs sightseeing vs logistics
- ✅ Parallel fan‑out stations (weather + hotels + sights) with a synthesis step
- ✅ Local retrieval mode (TF‑IDF RAG) over a curated travel knowledge base (no web needed)
- ✅ Async I/O + exponential backoff (httpx + tenacity) for mock APIs (inventory/weather style)
- ✅ Strict Pydantic output schema (`TravelPlan`)
- ✅ Self‑healing JSON repair loop (fix invalid outputs without rerunning expensive tools)
- ✅ Config-driven via `configs/*.yaml` and `.env` overrides
- ✅ Deterministic artifacts in `outputs/<run_id>/` and event stream logging
- ✅ ADK Eval scaffolding (user simulation files + CLI commands)
- ✅ CI unit tests

## Run
```bash
pip install -r requirements.txt
cp .env.example .env
# set GOOGLE_API_KEY
```

Open:
- `pipeline/00_Run_All_Pipeline.ipynb`

## ADK tool compatibility note
If you see errors like `KeyError: 'query'` or `KeyError: 'latitude'` during tool declaration,
ensure `FunctionTool(...)` wraps a **function or bound method** (e.g., `obj.__call__`) rather than
a callable object instance. This repo already applies that pattern.

## Customize
- Edit configs in `configs/`
- Update local knowledge base in `data/knowledge_base.md`

## ML Kitchen
- User request = order ticket
- Router = expo
- Local KB / RAG = walk-in fridge
- Tools (weather/search) = suppliers
- Parallel stations = prep line
- Pydantic schema = plating standard
- Eval/tests = health inspection
