from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class RouterDecision(BaseModel):
    route: Literal["itinerary", "weather", "lodging", "sightseeing", "logistics", "unknown"]
    rationale: str
    destination: Optional[str] = None
    number_of_days: Optional[int] = None
    budget: Optional[Literal["low", "medium", "high"]] = None
    interests: List[str] = Field(default_factory=list)


class DayPlan(BaseModel):
    day: int
    morning: str
    afternoon: str
    evening: str
    notes: List[str] = Field(default_factory=list)


class TravelPlan(BaseModel):
    destination: str
    days: int
    budget: str
    interests: List[str] = Field(default_factory=list)

    weather_summary: str = ""
    lodging_recommendations: List[str] = Field(default_factory=list)
    sightseeing_recommendations: List[str] = Field(default_factory=list)
    logistics_tips: List[str] = Field(default_factory=list)

    itinerary: List[DayPlan]
    packing_list: List[str] = Field(default_factory=list)

    disclaimers: List[str] = Field(default_factory=list)

    artifacts_dir: str
    config_hash: str
