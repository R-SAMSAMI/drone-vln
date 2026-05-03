from __future__ import annotations

from uav_vln_capstone.src.altitude import analyze_altitude_profile
from uav_vln_capstone.src.navigation import a_star_path
from uav_vln_capstone.src.planner import plan_openai_assisted, plan_rule_based, plan_vision_guided
from uav_vln_capstone.src.rendering import render_scene
from uav_vln_capstone.src.schemas import EpisodeResult, EvaluationMetrics, Scene


def run_navigation_episode(scene: Scene, planner_name: str, demo_mode: bool) -> EpisodeResult:
    optimal_path = a_star_path(scene, scene.start, scene.goal, allow_structures=True)
    if planner_name == "openai-assisted":
        predicted_path, planner_trace = plan_openai_assisted(scene, demo_mode)
        planner_used = "OpenAI-assisted planner" if not demo_mode else "OpenAI-assisted fallback"
    elif planner_name == "vision-guided":
        predicted_path, planner_trace = plan_vision_guided(scene)
        planner_used = "Vision-guided planner"
    else:
        predicted_path, planner_trace = plan_rule_based(scene)
        planner_used = "Rule-based planner"

    altitude = analyze_altitude_profile(scene, predicted_path)
    metrics = _evaluate(scene, predicted_path, optimal_path, altitude.altitude_change_penalty)
    image = render_scene(scene, predicted_path, optimal_path, show_goal=True)

    scene_summary = (
        f"{scene.difficulty.title()} scene on a {scene.width}x{scene.height} grid with "
        f"{len(scene.landmarks)} landmarks and {sum(cell == 'blocked' for row in scene.terrain for cell in row)} blocked cells."
    )

    return EpisodeResult(
        instruction=scene.instruction,
        instruction_source="user" if getattr(scene, "instruction_is_user_supplied", False) else "generated",
        scene_summary=scene_summary,
        planner_used=planner_used,
        start=scene.start,
        goal=scene.goal,
        goal_label=scene.goal_label,
        referenced_landmarks=scene.referenced_landmarks,
        predicted_path=predicted_path,
        optimal_path=optimal_path,
        planner_trace=planner_trace,
        metrics=metrics,
        cruise_altitude_m=altitude.cruise_altitude_m,
        target_height_m=altitude.target_height_m,
        min_required_altitude_m=altitude.min_required_m,
        max_required_altitude_m=altitude.max_required_m,
        total_climb_m=altitude.total_climb_m,
        total_descent_m=altitude.total_descent_m,
        altitude_profile_m=altitude.profile_m,
        rendered_map=image,
    )


def _evaluate(
    scene: Scene,
    predicted_path: list[tuple[int, int]],
    optimal_path: list[tuple[int, int]],
    altitude_change_penalty: float,
) -> EvaluationMetrics:
    success = bool(predicted_path) and predicted_path[-1] == scene.goal
    collisions = 0
    visited = set(predicted_path)
    mentioned_total = len(scene.referenced_landmarks)
    mentioned_hits = 0
    for name in scene.referenced_landmarks:
        landmark = scene.landmarks[name]
        if any(abs(px - landmark[0]) + abs(py - landmark[1]) <= 1 for px, py in visited):
            mentioned_hits += 1

    if len(predicted_path) <= 1 or len(optimal_path) <= 1:
        efficiency = 0.0
    else:
        efficiency = min((len(optimal_path) - 1) / (len(predicted_path) - 1), 1.0)

    adherence = mentioned_hits / mentioned_total if mentioned_total else 1.0

    return EvaluationMetrics(
        success=success,
        path_efficiency=round(efficiency, 2),
        instruction_adherence=round(adherence, 2),
        collisions=collisions,
        altitude_change_penalty=altitude_change_penalty,
    )
