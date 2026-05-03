from __future__ import annotations

from dataclasses import dataclass

from uav_vln_capstone.src.heights import landmark_height_m
from uav_vln_capstone.src.schemas import Coord, Scene


MIN_FLIGHT_ALTITUDE_M = 22.0
SAFETY_CLEARANCE_M = 8.0
TARGET_INSPECTION_BUFFER_M = 10.0
NEARBY_RADIUS = 1
GROUND_ALTITUDE_M = 0.0


@dataclass(frozen=True)
class AltitudeAnalysis:
    profile_m: list[float]
    cruise_altitude_m: float
    min_required_m: float
    max_required_m: float
    total_climb_m: float
    total_descent_m: float
    altitude_change_penalty: float
    target_height_m: float


def analyze_altitude_profile(scene: Scene, path: list[Coord]) -> AltitudeAnalysis:
    if not path:
        return AltitudeAnalysis(
            profile_m=[],
            cruise_altitude_m=MIN_FLIGHT_ALTITUDE_M,
            min_required_m=MIN_FLIGHT_ALTITUDE_M,
            max_required_m=MIN_FLIGHT_ALTITUDE_M,
            total_climb_m=0.0,
            total_descent_m=0.0,
            altitude_change_penalty=0.0,
            target_height_m=landmark_height_m(scene.goal_label),
        )

    target_height = landmark_height_m(scene.goal_label)
    profile: list[float] = []
    current_altitude = GROUND_ALTITUDE_M
    climb = 0.0
    descent = 0.0
    min_required = float("inf")
    max_required = 0.0
    cruise_candidates: list[float] = []

    for idx, coord in enumerate(path):
        required = required_altitude_m(scene, coord)
        if idx >= max(0, len(path) - 3):
            required = max(required, target_height + TARGET_INSPECTION_BUFFER_M)
        min_required = min(min_required, required)
        max_required = max(max_required, required)

        desired = max(required, MIN_FLIGHT_ALTITUDE_M)

        if desired > current_altitude:
            climb += desired - current_altitude
        elif desired < current_altitude:
            descent += current_altitude - desired
        current_altitude = desired
        profile.append(round(current_altitude, 1))
        if idx < len(path) - 3:
            cruise_candidates.append(current_altitude)

    penalty = round((climb + descent) / 10.0, 2)
    cruise_altitude = round(max(cruise_candidates) if cruise_candidates else max(profile, default=MIN_FLIGHT_ALTITUDE_M), 1)
    return AltitudeAnalysis(
        profile_m=profile,
        cruise_altitude_m=cruise_altitude,
        min_required_m=round(min_required if min_required != float("inf") else MIN_FLIGHT_ALTITUDE_M, 1),
        max_required_m=round(max_required, 1),
        total_climb_m=round(climb, 1),
        total_descent_m=round(descent, 1),
        altitude_change_penalty=penalty,
        target_height_m=round(target_height, 1),
    )


def required_altitude_m(scene: Scene, coord: Coord) -> float:
    highest_structure = 0.0
    x, y = coord
    for name, landmark_coord in scene.landmarks.items():
        lx, ly = landmark_coord
        if abs(lx - x) <= NEARBY_RADIUS and abs(ly - y) <= NEARBY_RADIUS:
            highest_structure = max(highest_structure, landmark_height_m(name))
    return max(MIN_FLIGHT_ALTITUDE_M, highest_structure + SAFETY_CLEARANCE_M)
