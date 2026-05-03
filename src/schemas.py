from __future__ import annotations

from pydantic import BaseModel, Field


Coord = tuple[int, int]


class Scene(BaseModel):
    seed: int
    difficulty: str
    width: int
    height: int
    terrain: list[list[str]]
    no_fly_cells: list[Coord] = Field(default_factory=list)
    landmarks: dict[str, Coord]
    launch_pads: dict[str, Coord]
    start_label: str
    start: Coord
    goal: Coord
    goal_label: str
    instruction: str
    referenced_landmarks: list[str]
    instruction_is_user_supplied: bool = False


class EvaluationMetrics(BaseModel):
    success: bool
    path_efficiency: float = Field(ge=0.0)
    instruction_adherence: float = Field(ge=0.0, le=1.0)
    collisions: int = Field(ge=0)
    altitude_change_penalty: float = Field(ge=0.0)


class EpisodeResult(BaseModel):
    instruction: str
    instruction_source: str
    scene_summary: str
    planner_used: str
    start: Coord
    goal: Coord
    goal_label: str
    referenced_landmarks: list[str]
    predicted_path: list[Coord]
    optimal_path: list[Coord]
    planner_trace: list[str]
    metrics: EvaluationMetrics
    cruise_altitude_m: float
    target_height_m: float
    min_required_altitude_m: float
    max_required_altitude_m: float
    total_climb_m: float
    total_descent_m: float
    altitude_profile_m: list[float]
    rendered_map: object

    model_config = {"arbitrary_types_allowed": True}
