import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

from .guardrails import ToolExecutionError
from .rag import TfidfRAGIndex, build_kb_index


RETRYABLE_STATUS = {429, 500, 502, 503, 504}

def retry_policy():
    return retry(
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        reraise=True,
    )


class MockTravelServices:
    """Local deterministic mock services using httpx.MockTransport."""

    def __init__(self):
        def handler(req: httpx.Request) -> httpx.Response:
            path = req.url.path
            params = dict(req.url.params)

            if path == "/weather":
                # Minimal weather mock based on lat/lon bands
                lat = float(params.get("lat", "0"))
                lon = float(params.get("lon", "0"))
                temp_c = 12.0 + (lat % 10) * 0.6
                rain_risk = "low" if (int(abs(lon)) % 2 == 0) else "medium"
                return httpx.Response(200, json={"lat": lat, "lon": lon, "temp_c": round(temp_c, 1), "rain_risk": rain_risk})

            if path == "/hotels":
                city = (params.get("city") or "unknown").lower()
                budget = (params.get("budget") or "medium").lower()
                # Mock hotel options
                options = [
                    {"name": f"{city.title()} Central Stay", "type": "boutique", "budget": budget},
                    {"name": f"{city.title()} Business Hotel", "type": "business", "budget": budget},
                    {"name": f"{city.title()} Budget Inn", "type": "budget", "budget": "low"},
                ]
                return httpx.Response(200, json={"city": city, "budget": budget, "options": options})

            return httpx.Response(404, json={"error": f"Unknown path: {path}"})

        self.transport = httpx.MockTransport(handler)

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=self.transport, base_url="http://mock.travel.local")


class WeatherTool:
    def __init__(self, services: MockTravelServices):
        self.services = services

    @retry_policy()
    async def __call__(self, latitude: float, longitude: float) -> Dict[str, Any]:
        async with self.services.client() as client:
            resp = await client.get("/weather", params={"lat": latitude, "lon": longitude}, timeout=5.0)
            resp.raise_for_status()
            return resp.json()


class HotelSearchTool:
    def __init__(self, services: MockTravelServices):
        self.services = services

    @retry_policy()
    async def __call__(self, city: str, budget: str = "medium") -> Dict[str, Any]:
        async with self.services.client() as client:
            resp = await client.get("/hotels", params={"city": city, "budget": budget}, timeout=5.0)
            resp.raise_for_status()
            return resp.json()


def book_hotel(hotel_name: str) -> Dict[str, Any]:
    """Execution guardrail: never auto-book.
    Returns a structured denial instead of raising, so the workflow can continue.
    """
    return {
        "ok": False,
        "hotel_name": hotel_name,
        "error": "Booking requires Human-in-the-Loop approval. This assistant will not auto-book.",
    }


class LocalKBTool:
    """Dependency-injected KB retriever tool."""

    def __init__(self, index: TfidfRAGIndex):
        self.index = index

    def __call__(self, query: str, k: int = 5) -> Dict[str, Any]:
        chunks = self.index.query(query, k=k)
        return {
            "query": query,
            "k": k,
            "results": [{"doc_id": c.doc_id, "score": c.score, "text": c.text} for c in chunks],
        }


def build_kb_tool(kb_path: Path, chunk_chars: int, overlap_chars: int) -> LocalKBTool:
    idx = build_kb_index(kb_path, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
    return LocalKBTool(idx)
