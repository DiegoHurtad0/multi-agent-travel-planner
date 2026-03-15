import os
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.tools import FunctionTool

from .config import load_all_configs
from .tools import MockTravelServices, WeatherTool, HotelSearchTool, book_hotel, build_kb_tool
from .schemas import TravelPlan


@dataclass
class WorkflowBundle:
    router_agent: Any
    parallel_agent: Any
    synthesis_agent: Any
    repair_agent: Any
    root_agent: Any


def build_travel_workflow(config_dir: Path, kb_path: Path) -> WorkflowBundle:
    """Factory pattern: build fresh agents each time (no parent reuse issues in notebooks)."""
    cfg = load_all_configs(config_dir)
    prompts = cfg["prompts"]
    models = cfg.get("models", {})

    runtime = cfg.get("app", {})
    retrieval = cfg.get("retrieval", {})

    services = MockTravelServices()
    
    # IMPORTANT (ADK Automatic Function Calling compatibility):
    # - Avoid callable-instance introspection edge cases under Py3.12 (deferred annotations).
    # - Avoid Gemini rejecting duplicate function declarations (e.g., multiple '__call__').
    # We wrap each tool in a uniquely-named function.
    _weather_impl = WeatherTool(services)
    
    async def get_weather(latitude: float, longitude: float):
        return await _weather_impl(latitude=latitude, longitude=longitude)
    
    _hotel_impl = HotelSearchTool(services)
    
    async def search_hotels(city: str, budget: str = "medium"):
        return await _hotel_impl(city=city, budget=budget)
    
    weather_tool = FunctionTool(get_weather)
    hotel_tool = FunctionTool(search_hotels)
    book_tool = FunctionTool(book_hotel)

    # Local KB retrieval tool
    kb_tool_impl = build_kb_tool(
        kb_path=kb_path,
        chunk_chars=retrieval.get("chunk_chars", 900),
        overlap_chars=retrieval.get("overlap_chars", 120),
    )
    # Wrap KB retriever with a uniquely-named function (avoid duplicate '__call__' declarations)
    def retrieve_kb(query: str, k: int = 5):
        return kb_tool_impl(query=query, k=k)
    
    kb_tool = FunctionTool(retrieve_kb)

    router_agent = LlmAgent(
        name="TravelRouterAgent",
        model=models.get("router", os.getenv("MODEL_ROUTER", "gemini-2.5-flash")),
        description="Routes travel queries.",
        instruction=prompts.get("router_instruction", ""),
        output_key="router_decision_json",
    )

    weather_agent = LlmAgent(
        name="WeatherAgent",
        model=models.get("research", os.getenv("MODEL_RESEARCH", "gemini-2.5-flash")),
        description="Weather station.",
        instruction=prompts.get("weather_agent_instruction", ""),
        tools=[weather_tool],
        output_key="weather_notes",
    )

    lodging_agent = LlmAgent(
        name="LodgingAgent",
        model=models.get("research", os.getenv("MODEL_RESEARCH", "gemini-2.5-flash")),
        description="Lodging station.",
        instruction=prompts.get("lodging_agent_instruction", ""),
        tools=[kb_tool, hotel_tool, book_tool],
        output_key="lodging_notes",
    )

    sightseeing_agent = LlmAgent(
        name="SightseeingAgent",
        model=models.get("research", os.getenv("MODEL_RESEARCH", "gemini-2.5-flash")),
        description="Sightseeing station.",
        instruction=prompts.get("sightseeing_agent_instruction", ""),
        tools=[kb_tool],
        output_key="sightseeing_notes",
    )

    logistics_agent = LlmAgent(
        name="LogisticsAgent",
        model=models.get("research", os.getenv("MODEL_RESEARCH", "gemini-2.5-flash")),
        description="Logistics station.",
        instruction=prompts.get("logistics_agent_instruction", ""),
        tools=[kb_tool],
        output_key="logistics_notes",
    )

    parallel_agent = ParallelAgent(
        name="ParallelStations",
        description="Fan-out: weather + lodging + sightseeing + logistics in parallel.",
        sub_agents=[weather_agent, lodging_agent, sightseeing_agent, logistics_agent],
    )

    synthesis_agent = LlmAgent(
        name="ItinerarySynthesisAgent",
        model=models.get("synthesis", os.getenv("MODEL_SYNTHESIS", "gemini-2.5-flash")),
        description="Outputs strict TravelPlan JSON.",
        instruction=prompts.get("itinerary_synthesis_instruction", ""),
        output_key="travel_plan_json",
    )

    repair_agent = LlmAgent(
        name="TravelPlanRepairAgent",
        model=models.get("repair", os.getenv("MODEL_REPAIR", "gemini-2.5-flash")),
        description="Repairs invalid TravelPlan JSON without rerunning tools.",
        instruction=prompts.get("repair_instruction", ""),
        output_key="travel_plan_repaired_json",
    )

    # Root: router + parallel + synthesis (controller can also route, but this is fine for demo)
    root_agent = SequentialAgent(
        name="TravelPlannerWorkflow",
        description="Router -> Parallel stations -> Synthesis",
        sub_agents=[router_agent, parallel_agent, synthesis_agent],
    )

    return WorkflowBundle(
        router_agent=router_agent,
        parallel_agent=parallel_agent,
        synthesis_agent=synthesis_agent,
        repair_agent=repair_agent,
        root_agent=root_agent,
    )
