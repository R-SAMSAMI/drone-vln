from __future__ import annotations

from dataclasses import dataclass

from uav_vln_capstone.src.altitude import analyze_altitude_profile
from uav_vln_capstone.src.camera import CELL_SIZE_M
from uav_vln_capstone.src.navigation import a_star_path, energy_aware_path, move_distance
from uav_vln_capstone.src.schemas import Coord, Scene
from uav_vln_capstone.src.scene import extract_landmark_mentions


HORIZONTAL_SPEED_MPS = 11.0
CLIMB_SPEED_MPS = 3.0
DESCENT_SPEED_MPS = 4.0

CAFE_PREP_SECONDS = {
    "Medical Base West": 35.0,
    "Medical Base East": 50.0,
}


@dataclass
class CafeRecommendation:
    cafe_label: str
    cafe_coord: Coord
    student_label: str
    student_coord: Coord
    route: list[Coord]
    baseline_route: list[Coord]
    distance_m: float
    baseline_distance_m: float
    prep_seconds: float
    eta_min: float
    battery_pct: float
    risk_points: float
    score: float
    cruise_altitude_m: float
    total_climb_m: float
    total_descent_m: float
    altitude_penalty: float
    altitude_profile_m: list[float]
    eta_norm: float = 0.0
    battery_norm: float = 0.0
    risk_norm: float = 0.0
    distance_norm: float = 0.0


def resolve_student_location(scene: Scene, selected_label: str, free_text: str) -> str:
    if free_text.strip():
        mentions = extract_landmark_mentions(scene, free_text)
        for name in reversed(mentions):
            if name in scene.landmarks and name not in {"trees", "tree cluster east", "tree cluster south", "antenna", "parking lot", "pond"}:
                return name
    return selected_label


def rank_cafes(scene: Scene, student_label: str, priority: str) -> list[CafeRecommendation]:
    student_coord = scene.landmarks[student_label]
    recommendations: list[CafeRecommendation] = []

    for cafe_label, cafe_coord in scene.launch_pads.items():
        route = energy_aware_path(scene, cafe_coord, student_coord)
        baseline = a_star_path(scene, cafe_coord, student_coord, allow_structures=True)
        altitude = analyze_altitude_profile(scene, route)
        distance_m = round(path_distance_m(route), 1)
        baseline_distance_m = round(path_distance_m(baseline), 1)
        prep_seconds = CAFE_PREP_SECONDS.get(cafe_label, 45.0)
        eta_min = round(estimate_eta_minutes(distance_m, altitude.total_climb_m, altitude.total_descent_m, prep_seconds), 2)
        battery_pct = round(estimate_battery_pct(distance_m, altitude.total_climb_m, altitude.total_descent_m, route, scene), 2)
        risk_points = route_risk_points(route, scene)
        recommendations.append(
            CafeRecommendation(
                cafe_label=cafe_label,
                cafe_coord=cafe_coord,
                student_label=student_label,
                student_coord=student_coord,
                route=route,
                baseline_route=baseline,
                distance_m=distance_m,
                baseline_distance_m=baseline_distance_m,
                prep_seconds=prep_seconds,
                eta_min=eta_min,
                battery_pct=battery_pct,
                risk_points=risk_points,
                score=0.0,
                cruise_altitude_m=altitude.cruise_altitude_m,
                total_climb_m=altitude.total_climb_m,
                total_descent_m=altitude.total_descent_m,
                altitude_penalty=altitude.altitude_change_penalty,
                altitude_profile_m=altitude.profile_m,
            )
        )

    _assign_scores(recommendations, priority)
    recommendations.sort(key=lambda item: item.score)
    return recommendations


def path_distance_m(path: list[Coord]) -> float:
    if len(path) < 2:
        return 0.0
    total = 0.0
    for current, nxt in zip(path, path[1:]):
        total += move_distance(current, nxt) * CELL_SIZE_M
    return total


def estimate_eta_minutes(distance_m: float, climb_m: float, descent_m: float, prep_seconds: float) -> float:
    seconds = prep_seconds
    seconds += distance_m / HORIZONTAL_SPEED_MPS
    seconds += climb_m / CLIMB_SPEED_MPS
    seconds += descent_m / DESCENT_SPEED_MPS
    return seconds / 60.0


def estimate_battery_pct(distance_m: float, climb_m: float, descent_m: float, route: list[Coord], scene: Scene) -> float:
    overflight_cells = sum(1 for x, y in route if scene.terrain[y][x] == "blocked")
    buffer_cells = sum(1 for cell in route if near_no_fly_cell(scene, cell))
    return (distance_m * 0.018) + (climb_m * 0.22) + (descent_m * 0.05) + (overflight_cells * 1.4) + (buffer_cells * 0.35)


def _assign_scores(recommendations: list[CafeRecommendation], priority: str) -> None:
    eta_values = [item.eta_min for item in recommendations]
    battery_values = [item.battery_pct for item in recommendations]
    risk_values = [item.risk_points for item in recommendations]
    distance_values = [item.distance_m for item in recommendations]

    eta_min_v, eta_max_v = min(eta_values), max(eta_values)
    battery_min_v, battery_max_v = min(battery_values), max(battery_values)
    risk_min_v, risk_max_v = min(risk_values), max(risk_values)
    distance_min_v, distance_max_v = min(distance_values), max(distance_values)

    for item in recommendations:
        eta_norm = _normalize(item.eta_min, eta_min_v, eta_max_v)
        battery_norm = _normalize(item.battery_pct, battery_min_v, battery_max_v)
        risk_norm = _normalize(item.risk_points, risk_min_v, risk_max_v)
        distance_norm = _normalize(item.distance_m, distance_min_v, distance_max_v)
        item.eta_norm = round(eta_norm, 3)
        item.battery_norm = round(battery_norm, 3)
        item.risk_norm = round(risk_norm, 3)
        item.distance_norm = round(distance_norm, 3)

        if priority == "Fastest":
            item.score = round((eta_norm * 0.75) + (battery_norm * 0.15) + (risk_norm * 0.10), 3)
        elif priority == "Lowest Battery":
            item.score = round((battery_norm * 0.75) + (eta_norm * 0.15) + (risk_norm * 0.10), 3)
        else:
            item.score = round(
                (eta_norm * 0.50)
                + (battery_norm * 0.25)
                + (risk_norm * 0.15)
                + (distance_norm * 0.10),
                3,
            )


def _normalize(value: float, min_value: float, max_value: float) -> float:
    if max_value <= min_value:
        return 0.0
    return (value - min_value) / (max_value - min_value)


def route_risk_points(route: list[Coord], scene: Scene) -> float:
    near_no_fly_count = sum(1 for cell in route if near_no_fly_cell(scene, cell))
    overflight_count = sum(1 for x, y in route if scene.terrain[y][x] == "blocked")
    return round((near_no_fly_count * 0.6) + (overflight_count * 1.8), 2)


def near_no_fly_cell(scene: Scene, coord: Coord, radius: int = 2) -> bool:
    x, y = coord
    for nx, ny in scene.no_fly_cells:
        if abs(nx - x) <= radius and abs(ny - y) <= radius:
            return True
    return False
