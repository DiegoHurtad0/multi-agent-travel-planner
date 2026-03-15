from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from hashlib import sha1
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from travel_planner_agent.config import load_all_configs, config_hash
from travel_planner_agent.agent import build_travel_workflow
from travel_planner_agent.schemas import TravelPlan

def stable_run_id(question: str, cfg_hash: str) -> str:
    return sha1(f"{question}|{cfg_hash}".encode("utf-8")).hexdigest()[:12]

def extract_json_candidate(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    s = text.find("{"); e = text.rfind("}")
    if s != -1 and e != -1 and e > s:
        return text[s:e+1]
    return text

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", required=True)
    args = ap.parse_args()

    CONFIG_DIR = (ROOT / "configs").resolve()
    cfg = load_all_configs(CONFIG_DIR)
    cfg_hash = config_hash(cfg)
    KB_PATH = (ROOT / "data" / "knowledge_base.md").resolve()

    out_root = (ROOT / cfg["artifacts"]["output_root"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    run_id = stable_run_id(args.question, cfg_hash)
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_travel_workflow(CONFIG_DIR, KB_PATH)

    APP_NAME = os.getenv("APP_NAME", cfg["app"]["app_name"])
    USER_ID = os.getenv("USER_ID", cfg["app"]["user_id"])
    SESSION_ID = os.getenv("SESSION_ID", cfg["app"]["session_id"])

    session_service = InMemorySessionService()
    s = await session_service.get_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)
    if s is None:
        await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)

    runner = Runner(agent=bundle.root_agent, app_name=APP_NAME, session_service=session_service)
    events_iter = runner.run_async(user_id=USER_ID, session_id=SESSION_ID,
                                  new_message=types.Content(role="user", parts=[types.Part(text=args.question)]))

    final_text = ""
    with (out_dir/"events.jsonl").open("w", encoding="utf-8") as f:
        async for ev in events_iter:
            f.write(json.dumps(getattr(ev, "__dict__", str(ev)), ensure_ascii=False, default=str) + "\n")
            if hasattr(ev, "is_final_response") and ev.is_final_response():
                c = getattr(ev, "content", None)
                if c and getattr(c, "parts", None):
                    final_text = "".join(getattr(p, "text", "") for p in c.parts if getattr(p, "text", "")).strip()

    (out_dir/"final_raw.txt").write_text(final_text, encoding="utf-8")
    plan = TravelPlan.model_validate_json(extract_json_candidate(final_text))
    (out_dir/"final_plan.json").write_text(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("Artifacts:", out_dir)

if __name__ == "__main__":
    asyncio.run(main())
