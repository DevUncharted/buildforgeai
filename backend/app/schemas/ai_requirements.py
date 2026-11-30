from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.intent import CompilerIntent, RoomCategory, RoomIntent


class ParkingRequirement(BaseModel):
    """Structured parking requirement extracted from natural language."""

    required: bool = False
    capacity: int = Field(default=0, ge=0, le=50)


class RoomProgramSummary(BaseModel):
    """Structured room quantities extracted from a building brief."""

    bedrooms: int = Field(default=1, ge=0, le=20)
    bathrooms: int = Field(default=1, ge=0, le=20)
    kitchen: int = Field(default=1, ge=0, le=10)
    living: int = Field(default=1, ge=0, le=10)
    corridor: int = Field(default=0, ge=0, le=10)
    pooja: int = Field(default=0, ge=0, le=5)


class StructuredBuildingRequirements(BaseModel):
    """
    Rich machine-readable building requirements produced by Gemini (with optional
    sourced RAG context) before deterministic validation and conversion to
    CompilerIntent for the MILP engine.
    """

    building_type: str = Field(default="residential", description="Type of building (e.g., residential, duplex, villa).")
    floors: int = Field(default=1, ge=1, le=20, description="Total number of storeys/floors (G+1 = 2).")
    plot_area_sqft: float | None = Field(default=None, gt=0, description="Total plot area in sq ft if specified.")
    plot_width_ft: float | None = Field(default=None, gt=0, description="Plot width in feet if specified.")
    plot_depth_ft: float | None = Field(default=None, gt=0, description="Plot depth in feet if specified.")
    front_road_setback_ft: float = Field(default=5.0, ge=0.0, le=50.0, description="Front road setback in feet.")
    rooms: RoomProgramSummary = Field(default_factory=RoomProgramSummary)
    room_intents: list[RoomIntent] = Field(
        default_factory=list,
        description="Optional explicit room list with minimum areas in sq ft.",
    )
    parking: ParkingRequirement = Field(default_factory=ParkingRequirement)
    requirements: list[str] = Field(default_factory=list, description="Functional requirements (e.g., sufficient ventilation).")
    constraints: list[str] = Field(default_factory=list, description="Hard constraints mentioned by the user.")
    preferences: list[str] = Field(default_factory=list, description="Soft design preferences.")
    priorities: list[str] = Field(default_factory=list, description="Ranked design priorities.")
    vertical_circulation: Literal["shared", "independent", "hybrid"] | None = None
    floor_allocation: Literal["ground_floor_only", "distributed"] | None = None
    families_count: int = Field(default=1, ge=1, le=20)
    unit_organization: Literal["grouped", "distributed", "stacked"] | None = None
    entrance_strategy: Literal["shared", "independent", "controlled_shared"] | None = None
    confidence_score: float = Field(default=0.9, ge=0.0, le=1.0)
    retrieval_sources: list[str] = Field(
        default_factory=list,
        description="Source document citations used as informational context (never authoritative legal compliance).",
    )

    @model_validator(mode="after")
    def sync_dimensions_and_rooms(self) -> "StructuredBuildingRequirements":
        """Normalize plot dimensions and ensure room_intents matches room summary."""
        if self.plot_width_ft and self.plot_depth_ft and not self.plot_area_sqft:
            self.plot_area_sqft = round(self.plot_width_ft * self.plot_depth_ft, 2)
        elif self.plot_area_sqft and (not self.plot_width_ft or not self.plot_depth_ft):
            side = round(math.sqrt(self.plot_area_sqft) * 2.0) / 2.0
            self.plot_width_ft = side
            self.plot_depth_ft = round((self.plot_area_sqft / side) * 2.0) / 2.0
        elif not self.plot_width_ft or not self.plot_depth_ft:
            self.plot_width_ft = 40.0
            self.plot_depth_ft = 40.0
            self.plot_area_sqft = 1600.0

        if not self.room_intents:
            generated: list[RoomIntent] = []
            for _ in range(self.rooms.bedrooms):
                generated.append(RoomIntent(room_type=RoomCategory.BEDROOM, min_area_sqft=None))
            for _ in range(self.rooms.living):
                generated.append(RoomIntent(room_type=RoomCategory.LIVING, min_area_sqft=None))
            for _ in range(self.rooms.kitchen):
                generated.append(RoomIntent(room_type=RoomCategory.KITCHEN, min_area_sqft=None))
            for _ in range(self.rooms.bathrooms):
                generated.append(RoomIntent(room_type=RoomCategory.BATHROOM, min_area_sqft=None))
            for _ in range(self.rooms.corridor):
                generated.append(RoomIntent(room_type=RoomCategory.CORRIDOR, min_area_sqft=None))
            for _ in range(self.rooms.pooja):
                generated.append(RoomIntent(room_type=RoomCategory.POOJA, min_area_sqft=None))
            if not generated:
                generated = [
                    RoomIntent(room_type=RoomCategory.BEDROOM, min_area_sqft=None),
                    RoomIntent(room_type=RoomCategory.LIVING, min_area_sqft=None),
                    RoomIntent(room_type=RoomCategory.KITCHEN, min_area_sqft=None),
                    RoomIntent(room_type=RoomCategory.BATHROOM, min_area_sqft=None),
                ]
            self.room_intents = generated

        return self

    def to_compiler_intent(self) -> CompilerIntent:
        """
        Deterministically convert validated structured requirements into CompilerIntent
        for the downstream MILP constraint engine.
        """
        width = float(self.plot_width_ft or 40.0)
        depth = float(self.plot_depth_ft or 40.0)
        return CompilerIntent(
            plot_width=width,
            plot_depth=depth,
            floors=int(self.floors),
            front_road_setback=float(self.front_road_setback_ft),
            confidence_score=float(self.confidence_score),
            rooms=list(self.room_intents),
            vertical_circulation=self.vertical_circulation,
            floor_allocation=self.floor_allocation,
            families_count=int(self.families_count),
            unit_organization=self.unit_organization,
            entrance_strategy=self.entrance_strategy,
        )
