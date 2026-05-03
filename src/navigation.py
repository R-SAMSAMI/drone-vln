from __future__ import annotations

import heapq
import math

from uav_vln_capstone.src.altitude import GROUND_ALTITUDE_M, MIN_FLIGHT_ALTITUDE_M, required_altitude_m
from uav_vln_capstone.src.schemas import Coord, Scene


def in_bounds(scene: Scene, coord: Coord) -> bool:
    x, y = coord
    return 0 <= x < scene.width and 0 <= y < scene.height


def is_blocked(scene: Scene, coord: Coord) -> bool:
    x, y = coord
    return scene.terrain[y][x] == "blocked"


def is_no_fly(scene: Scene, coord: Coord) -> bool:
    return coord in set(scene.no_fly_cells)


def neighbors(
    scene: Scene,
    coord: Coord,
    *,
    allow_structures: bool = False,
    max_required_altitude_m: float | None = None,
) -> list[Coord]:
    x, y = coord
    candidates = [
        (x + 1, y),
        (x - 1, y),
        (x, y + 1),
        (x, y - 1),
        (x + 1, y + 1),
        (x + 1, y - 1),
        (x - 1, y + 1),
        (x - 1, y - 1),
    ]
    valid: list[Coord] = []
    for item in candidates:
        if not in_bounds(scene, item):
            continue
        if is_no_fly(scene, item):
            continue
        if max_required_altitude_m is not None and required_altitude_m(scene, item) > max_required_altitude_m:
            continue
        if not allow_structures and is_blocked(scene, item):
            continue
        valid.append(item)
    return valid


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def octile(a: Coord, b: Coord) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)


def move_distance(a: Coord, b: Coord) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return math.sqrt(2) if dx == 1 and dy == 1 else 1.0


def a_star_path(
    scene: Scene,
    start: Coord,
    goal: Coord,
    *,
    allow_structures: bool = False,
    max_required_altitude_m: float | None = None,
) -> list[Coord]:
    frontier: list[tuple[float, Coord]] = [(0.0, start)]
    came_from: dict[Coord, Coord | None] = {start: None}
    cost_so_far: dict[Coord, float] = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break

        for nxt in neighbors(
            scene,
            current,
            allow_structures=allow_structures,
            max_required_altitude_m=max_required_altitude_m,
        ):
            new_cost = cost_so_far[current] + move_distance(current, nxt)
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                priority = new_cost + octile(nxt, goal)
                heapq.heappush(frontier, (priority, nxt))
                came_from[nxt] = current

    if goal not in came_from:
        return [start]

    path = []
    current: Coord | None = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path


def a_star_path_with_avoid(
    scene: Scene,
    start: Coord,
    goal: Coord,
    avoid_cells: set[Coord],
    avoid_penalty: int = 10,
    *,
    max_required_altitude_m: float | None = None,
) -> list[Coord]:
    frontier: list[tuple[float, Coord]] = [(0.0, start)]
    came_from: dict[Coord, Coord | None] = {start: None}
    cost_so_far: dict[Coord, float] = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break

        for nxt in neighbors(scene, current, max_required_altitude_m=max_required_altitude_m):
            penalty = avoid_penalty if nxt in avoid_cells else 0
            new_cost = cost_so_far[current] + move_distance(current, nxt) + penalty
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                priority = new_cost + octile(nxt, goal)
                heapq.heappush(frontier, (priority, nxt))
                came_from[nxt] = current

    if goal not in came_from:
        return [start]

    path = []
    current: Coord | None = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path


ALTITUDE_HOLD_COST = 0.08
ALTITUDE_CHANGE_COST = 0.22
STRUCTURE_OVERFLIGHT_COST = 0.9
NO_FLY_BUFFER_COST = 1.6
TALL_STRUCTURE_BUFFER_COST = 0.9


def near_no_fly(scene: Scene, coord: Coord, radius: int = 2) -> bool:
    x, y = coord
    for nx, ny in scene.no_fly_cells:
        if abs(nx - x) <= radius and abs(ny - y) <= radius:
            return True
    return False


def energy_aware_path(
    scene: Scene,
    start: Coord,
    goal: Coord,
    *,
    avoid_cells: set[Coord] | None = None,
    avoid_penalty: float = 8.0,
    max_required_altitude_m: float | None = None,
) -> list[Coord]:
    frontier: list[tuple[float, Coord]] = [(0.0, start)]
    came_from: dict[Coord, Coord | None] = {start: None}
    cost_so_far: dict[Coord, float] = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            break

        current_required = GROUND_ALTITUDE_M if current == start else required_altitude_m(scene, current)
        for nxt in neighbors(
            scene,
            current,
            allow_structures=True,
            max_required_altitude_m=max_required_altitude_m,
        ):
            required_next = required_altitude_m(scene, nxt)
            edge_cost = move_distance(current, nxt)
            edge_cost += ALTITUDE_HOLD_COST * max(0.0, required_next - MIN_FLIGHT_ALTITUDE_M)
            edge_cost += ALTITUDE_CHANGE_COST * abs(required_next - current_required) / 10.0
            if is_blocked(scene, nxt):
                edge_cost += STRUCTURE_OVERFLIGHT_COST
            if near_no_fly(scene, nxt):
                edge_cost += NO_FLY_BUFFER_COST
            if required_next >= 30.0:
                edge_cost += TALL_STRUCTURE_BUFFER_COST
            if avoid_cells and nxt in avoid_cells:
                edge_cost += avoid_penalty

            new_cost = cost_so_far[current] + edge_cost
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                priority = new_cost + octile(nxt, goal)
                heapq.heappush(frontier, (priority, nxt))
                came_from[nxt] = current

    if goal not in came_from:
        return [start]

    path: list[Coord] = []
    current: Coord | None = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path
