from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import math
import re

from PIL import Image, ImageDraw, ImageFont

from uav_vln_capstone.src.altitude import required_altitude_m
from uav_vln_capstone.src.camera import CAMERA_TILE_PX, MAVIC_3T_WIDE, footprint_cells, render_nadir_camera_view
from uav_vln_capstone.src.heights import landmark_height_m
from uav_vln_capstone.src.navigation import a_star_path, energy_aware_path, move_distance
from uav_vln_capstone.src.rendering import render_swarm_scene
from uav_vln_capstone.src.schemas import Coord, Scene


SEARCH_ALTITUDE_M = 36.0
MAX_DRONE_ALTITUDE_M = 38.0
SEARCH_SPEED_MPS = 8.0
CELL_SIZE_M = 25.0
SWEEP_STRIDE_CELLS = 2

ALGORITHMS = ["Sector Sweep", "Spiral Search", "Risk-Aware Search"]


@dataclass(frozen=True)
class DroneReplay:
    label: str
    path: list[Coord]
    positions: list[Coord]
    search_distance_m: float
    gif_bytes: bytes


@dataclass(frozen=True)
class SwarmSearchResult:
    algorithm: str
    patient_label: str
    patient_coord: Coord
    language_hint: str
    hint_summary: str
    found_by: str
    detection_step: int
    detection_time_s: float
    coverage_pct: float
    responder_label: str
    responder_distance_m: float
    responder_eta_s: float
    drone_replays: list[DroneReplay]
    operator_gif_bytes: bytes
    detection_positions: dict[str, Coord]
    responder_route: list[Coord]


@dataclass(frozen=True)
class SearchHint:
    raw_text: str
    campus_side: str | None
    near_landmark: str | None
    directional_relation: str | None
    directional_landmark: str | None
    summary: str


def run_swarm_search(scene: Scene, patient_label: str, algorithm: str, language_hint: str = "") -> SwarmSearchResult:
    return _run_swarm_search(scene, patient_label, algorithm, language_hint, include_media=True)


def run_swarm_search_summary(scene: Scene, patient_label: str, algorithm: str, language_hint: str = "") -> SwarmSearchResult:
    return _run_swarm_search(scene, patient_label, algorithm, language_hint, include_media=False)


def _run_swarm_search(
    scene: Scene,
    patient_label: str,
    algorithm: str,
    language_hint: str,
    *,
    include_media: bool,
) -> SwarmSearchResult:
    patient_coord = scene.landmarks[patient_label]
    search_hint = parse_search_hint(scene, language_hint)
    base_items = list(scene.launch_pads.items())
    if len(base_items) != 2:
        raise ValueError("Swarm search requires exactly two medical bases.")

    base_paths: dict[str, list[Coord]] = {}
    for label, base_coord in base_items:
        zone = _zone_for_base(label)
        anchors = _search_anchors(scene, base_coord, zone, algorithm, search_hint)
        path = _stitch_search_path(scene, base_coord, anchors)
        base_paths[label] = path

    simulation = _simulate_detection(scene, base_paths, patient_coord)
    detection_positions = {
        label: positions[-1] for label, positions in simulation["positions"].items()
    }

    responder_label, responder_route = _pick_best_responder(scene, detection_positions, patient_coord)
    responder_distance_m = round(_path_distance_m(responder_route), 1)
    responder_eta_s = round(responder_distance_m / SEARCH_SPEED_MPS, 1)

    replays: list[DroneReplay] = []
    for label, full_path in base_paths.items():
        positions = simulation["positions"][label]
        gif_bytes = (
            build_search_gif(
                scene,
                positions,
                patient_coord,
                drone_label=label,
                algorithm=algorithm,
                found_by=simulation["found_by"],
                detection_step=simulation["detection_step"],
            )
            if include_media
            else b""
        )
        replays.append(
            DroneReplay(
                label=label,
                path=full_path,
                positions=positions,
                search_distance_m=round(_path_distance_m(positions), 1),
                gif_bytes=gif_bytes,
            )
        )

    coverage_pct = round(_coverage_percent(scene, simulation["positions"]), 1)
    detection_time_s = round(
        _path_distance_m(simulation["positions"][simulation["found_by"]]) / SEARCH_SPEED_MPS,
        1,
    )
    operator_gif_bytes = (
        build_operator_gif(
            scene,
            simulation["positions"],
            patient_coord,
            patient_label,
            simulation["found_by"],
            simulation["detection_step"],
            responder_route,
        )
        if include_media
        else b""
    )

    return SwarmSearchResult(
        algorithm=algorithm,
        patient_label=patient_label,
        patient_coord=patient_coord,
        language_hint=language_hint.strip(),
        hint_summary=search_hint.summary,
        found_by=simulation["found_by"],
        detection_step=simulation["detection_step"],
        detection_time_s=detection_time_s,
        coverage_pct=coverage_pct,
        responder_label=responder_label,
        responder_distance_m=responder_distance_m,
        responder_eta_s=responder_eta_s,
        drone_replays=replays,
        operator_gif_bytes=operator_gif_bytes,
        detection_positions=detection_positions,
        responder_route=responder_route,
    )


def build_search_gif(
    scene: Scene,
    positions: list[Coord],
    patient_coord: Coord,
    *,
    drone_label: str,
    algorithm: str,
    found_by: str,
    detection_step: int,
) -> bytes:
    frames: list[Image.Image] = []
    side_cells = footprint_cells(SEARCH_ALTITUDE_M, MAVIC_3T_WIDE)
    if side_cells % 2 == 0:
        side_cells += 1
    radius = side_cells // 2

    for idx, position in enumerate(positions):
        frame = render_nadir_camera_view(scene, position, altitude_m=SEARCH_ALTITUDE_M, spec=MAVIC_3T_WIDE).convert("RGBA")
        overlay = Image.new("RGBA", frame.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        title_font = _font(16, bold=True)
        body_font = _font(13)

        state = _drone_state(idx, detection_step, drone_label == found_by)
        badge_text = f"{drone_label}  |  Step {idx + 1}  |  {state}"
        badge_w = min(frame.size[0] - 24, 14 + int(len(badge_text) * 8.4))
        draw.rounded_rectangle([12, 10, 12 + badge_w, 44], radius=12, fill=(24, 49, 38, 180))
        draw.text((24, 18), badge_text, fill="white", font=title_font)

        if _target_visible(position, patient_coord, radius):
            px, py = _patient_pixel(position, patient_coord, radius)
            draw.ellipse([px - 16, py - 16, px + 16, py + 16], outline="#d92a2a", width=5)
            draw.line([(px - 10, py), (px + 10, py)], fill="#d92a2a", width=4)
            draw.line([(px, py - 10), (px, py + 10)], fill="#d92a2a", width=4)
            draw.rounded_rectangle([frame.size[0] - 204, 10, frame.size[0] - 12, 44], radius=12, fill=(217, 42, 42, 220))
            if idx == detection_step and drone_label == found_by:
                draw.text((frame.size[0] - 188, 18), "TARGET DETECTED", fill="white", font=title_font)
            else:
                draw.text((frame.size[0] - 140, 18), "Target in view", fill="white", font=title_font)
        elif idx == detection_step:
            draw.rounded_rectangle([frame.size[0] - 240, 10, frame.size[0] - 12, 44], radius=12, fill=(24, 49, 38, 190))
            draw.text((frame.size[0] - 224, 18), "Other drone found target", fill="white", font=body_font)

        frames.append(Image.alpha_composite(frame, overlay).convert("P", palette=Image.ADAPTIVE))

    if not frames:
        frames = [render_nadir_camera_view(scene, patient_coord, altitude_m=SEARCH_ALTITUDE_M, spec=MAVIC_3T_WIDE)]

    gif = BytesIO()
    frames[0].save(
        gif,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=260,
        loop=0,
        disposal=2,
    )
    return gif.getvalue()


def build_operator_gif(
    scene: Scene,
    positions_by_drone: dict[str, list[Coord]],
    patient_coord: Coord,
    patient_label: str,
    found_by: str,
    detection_step: int,
    responder_route: list[Coord],
) -> bytes:
    west_label = next(label for label in positions_by_drone if "west" in label.lower())
    east_label = next(label for label in positions_by_drone if "east" in label.lower())
    west_positions = positions_by_drone[west_label]
    east_positions = positions_by_drone[east_label]

    frames: list[Image.Image] = []
    total_steps = max(len(west_positions), len(east_positions))
    for idx in range(total_steps):
        west_partial = west_positions[: idx + 1]
        east_partial = east_positions[: idx + 1]
        frame = render_swarm_scene(
            scene,
            west_path=west_partial,
            east_path=east_partial,
            responder_path=[],
            patient_coord=patient_coord,
            patient_label=patient_label,
            found_by=found_by,
            detection_positions={
                west_label: west_partial[-1],
                east_label: east_partial[-1],
            },
            current_west=west_partial[-1],
            current_east=east_partial[-1],
            show_patient=idx >= detection_step,
        ).convert("RGBA")
        overlay = Image.new("RGBA", frame.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        title_font = _font(30, bold=True)
        body_font = _font(18)
        draw.rounded_rectangle([18, 18, 500, 88], radius=18, fill=(24, 49, 38, 210))
        draw.text((34, 26), "Operator Search Replay", fill="white", font=title_font)
        draw.text((34, 58), f"Step {idx + 1} | {_operator_state(idx, detection_step)}", fill="#dbe9df", font=body_font)
        if idx >= detection_step:
            draw.rounded_rectangle([frame.size[0] - 270, 18, frame.size[0] - 20, 80], radius=18, fill=(217, 42, 42, 230))
            draw.text((frame.size[0] - 244, 36), "Patient revealed", fill="white", font=body_font)
        frames.append(Image.alpha_composite(frame, overlay).convert("P", palette=Image.ADAPTIVE))

    if responder_route:
        for idx in range(1, len(responder_route)):
            west_current = west_positions[-1]
            east_current = east_positions[-1]
            frame = render_swarm_scene(
                scene,
                west_path=west_positions,
                east_path=east_positions,
                responder_path=responder_route[: idx + 1],
                patient_coord=patient_coord,
                patient_label=patient_label,
                found_by=found_by,
                detection_positions={
                    west_label: west_current,
                    east_label: east_current,
                },
                current_west=west_current,
                current_east=east_current,
                show_patient=True,
            ).convert("RGBA")
            overlay = Image.new("RGBA", frame.size, (255, 255, 255, 0))
            draw = ImageDraw.Draw(overlay)
            title_font = _font(30, bold=True)
            body_font = _font(18)
            draw.rounded_rectangle([18, 18, 500, 88], radius=18, fill=(24, 49, 38, 210))
            draw.text((34, 26), "Operator Search Replay", fill="white", font=title_font)
            draw.text((34, 58), f"Responder handoff | Segment {idx}", fill="#dbe9df", font=body_font)
            frames.append(Image.alpha_composite(frame, overlay).convert("P", palette=Image.ADAPTIVE))

    gif = BytesIO()
    frames[0].save(
        gif,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=230,
        loop=0,
        disposal=2,
    )
    return gif.getvalue()


def _search_anchors(scene: Scene, base_coord: Coord, zone: str, algorithm: str, search_hint: SearchHint) -> list[Coord]:
    candidates = _candidate_cells(scene, zone)
    if algorithm == "Sector Sweep":
        anchors = _sector_sweep(candidates)
    elif algorithm == "Spiral Search":
        anchors = _spiral_search(candidates, base_coord)
    elif algorithm == "Risk-Aware Search":
        anchors = _risk_aware_search(scene, candidates, base_coord)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return _apply_hint_bias(scene, anchors, search_hint)


def _sector_sweep(candidates: list[Coord]) -> list[Coord]:
    by_row: dict[int, list[Coord]] = {}
    for coord in candidates:
        by_row.setdefault(coord[1], []).append(coord)

    anchors: list[Coord] = []
    for idx, y in enumerate(sorted(by_row)):
        row = sorted(by_row[y], key=lambda item: item[0], reverse=bool(idx % 2))
        anchors.extend(row)
    return anchors


def _spiral_search(candidates: list[Coord], base_coord: Coord) -> list[Coord]:
    def sort_key(coord: Coord) -> tuple[float, float]:
        dx = coord[0] - base_coord[0]
        dy = coord[1] - base_coord[1]
        radius = max(abs(dx), abs(dy))
        angle = math.atan2(dy, dx)
        return (radius, angle)

    return sorted(candidates, key=sort_key)


def _risk_aware_search(scene: Scene, candidates: list[Coord], base_coord: Coord) -> list[Coord]:
    remaining = set(candidates)
    current = base_coord
    ordered: list[Coord] = []
    while remaining:
        nxt = min(
            remaining,
            key=lambda coord: (
                _risk_score(scene, coord) * 2.4
                + _euclidean(current, coord)
                + 0.35 * _euclidean(base_coord, coord)
            ),
        )
        ordered.append(nxt)
        remaining.remove(nxt)
        current = nxt
    return ordered


def parse_search_hint(scene: Scene, hint_text: str) -> SearchHint:
    lowered = hint_text.lower().strip()
    if not lowered:
        return SearchHint("", None, None, None, None, "No language hint used.")

    campus_side = None
    for side in ("north", "south", "east", "west"):
        if re.search(rf"\b{side}\s+side\b", lowered) or re.search(rf"\b{side}\s+of\s+campus\b", lowered):
            campus_side = side
            break

    near_landmark = None
    directional_relation = None
    directional_landmark = None
    patterns = _landmark_phrases(scene)

    for phrase, landmark in patterns.items():
        if re.search(rf"\b(near|close to|around)\s+{re.escape(phrase)}\b", lowered):
            near_landmark = landmark
        for relation in ("north", "south", "east", "west"):
            if re.search(rf"\b{relation}\s+of\s+{re.escape(phrase)}\b", lowered):
                directional_relation = relation
                directional_landmark = landmark

    summary_parts: list[str] = []
    if campus_side:
        summary_parts.append(f"campus-side hint: {campus_side}")
    if near_landmark:
        summary_parts.append(f"near {near_landmark}")
    if directional_relation and directional_landmark:
        summary_parts.append(f"{directional_relation} of {directional_landmark}")
    if not summary_parts:
        summary_parts.append("Text was provided, but no supported hint pattern was recognized.")

    return SearchHint(
        raw_text=hint_text.strip(),
        campus_side=campus_side,
        near_landmark=near_landmark,
        directional_relation=directional_relation,
        directional_landmark=directional_landmark,
        summary="; ".join(summary_parts),
    )


def _landmark_phrases(scene: Scene) -> dict[str, str]:
    phrases: dict[str, str] = {}
    for landmark in scene.landmarks:
        phrases[landmark.lower()] = landmark
        simplified = landmark.lower().replace("center", "").replace("hall", "").replace("recreation", "").replace("student activity", "").strip()
        if simplified:
            phrases[simplified] = landmark
        first = landmark.lower().split()[0]
        phrases[first] = landmark
    return dict(sorted(phrases.items(), key=lambda item: len(item[0]), reverse=True))


def _apply_hint_bias(scene: Scene, anchors: list[Coord], search_hint: SearchHint) -> list[Coord]:
    if not search_hint.raw_text:
        return anchors

    index_lookup = {coord: idx for idx, coord in enumerate(anchors)}
    return sorted(
        anchors,
        key=lambda coord: (_hint_priority(scene, coord, search_hint), index_lookup[coord]),
    )


def _hint_priority(scene: Scene, coord: Coord, search_hint: SearchHint) -> float:
    score = 0.0
    if search_hint.campus_side:
        score += _campus_side_score(scene, coord, search_hint.campus_side)
    if search_hint.near_landmark:
        score += 0.7 * _distance_to_landmark(scene, coord, search_hint.near_landmark)
    if search_hint.directional_relation and search_hint.directional_landmark:
        score += _directional_score(scene, coord, search_hint.directional_relation, search_hint.directional_landmark)
    return score


def _campus_side_score(scene: Scene, coord: Coord, side: str) -> float:
    x, y = coord
    if side == "north":
        return y
    if side == "south":
        return scene.height - y
    if side == "east":
        return scene.width - x
    return x


def _distance_to_landmark(scene: Scene, coord: Coord, landmark: str) -> float:
    lx, ly = scene.landmarks[landmark]
    return abs(coord[0] - lx) + abs(coord[1] - ly)


def _directional_score(scene: Scene, coord: Coord, relation: str, landmark: str) -> float:
    lx, ly = scene.landmarks[landmark]
    x, y = coord
    penalty = 0.0
    if relation == "north":
        penalty += 0 if y <= ly else (y - ly) * 3
        penalty += abs(x - lx) * 0.35
    elif relation == "south":
        penalty += 0 if y >= ly else (ly - y) * 3
        penalty += abs(x - lx) * 0.35
    elif relation == "east":
        penalty += 0 if x >= lx else (lx - x) * 3
        penalty += abs(y - ly) * 0.35
    elif relation == "west":
        penalty += 0 if x <= lx else (x - lx) * 3
        penalty += abs(y - ly) * 0.35
    return penalty


def _candidate_cells(scene: Scene, zone: str) -> list[Coord]:
    patient_side = footprint_cells(SEARCH_ALTITUDE_M, MAVIC_3T_WIDE)
    stride = max(SWEEP_STRIDE_CELLS, patient_side - 1)
    mid_x = scene.width // 2
    cells: list[Coord] = []

    if zone == "west":
        x_values = range(1, mid_x + 1, stride)
    else:
        x_values = range(mid_x, scene.width - 1, stride)

    for y in range(1, scene.height - 1, stride):
        for x in x_values:
            coord = _nearest_searchable(scene, (x, y))
            if coord and coord not in cells:
                cells.append(coord)
    return cells


def _nearest_searchable(scene: Scene, coord: Coord) -> Coord | None:
    x, y = coord
    for radius in range(0, 4):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                candidate = (x + dx, y + dy)
                if not (0 <= candidate[0] < scene.width and 0 <= candidate[1] < scene.height):
                    continue
                if candidate in scene.no_fly_cells:
                    continue
                if required_altitude_m(scene, candidate) > MAX_DRONE_ALTITUDE_M:
                    continue
                return candidate
    return None


def _stitch_search_path(scene: Scene, start: Coord, anchors: list[Coord]) -> list[Coord]:
    path = [start]
    current = start
    for anchor in anchors:
        if anchor == current:
            continue
        leg = energy_aware_path(
            scene,
            current,
            anchor,
            max_required_altitude_m=MAX_DRONE_ALTITUDE_M,
        )
        if len(leg) > 1:
            path.extend(leg[1:])
            current = leg[-1]
    return path


def _simulate_detection(scene: Scene, base_paths: dict[str, list[Coord]], patient_coord: Coord) -> dict[str, object]:
    side_cells = footprint_cells(SEARCH_ALTITUDE_M, MAVIC_3T_WIDE)
    if side_cells % 2 == 0:
        side_cells += 1
    radius = side_cells // 2

    positions: dict[str, list[Coord]] = {label: [] for label in base_paths}
    max_len = max(len(path) for path in base_paths.values())
    found_by = ""
    detection_step = max_len - 1

    for step in range(max_len):
        current_positions: dict[str, Coord] = {}
        for label, path in base_paths.items():
            pos = path[min(step, len(path) - 1)]
            positions[label].append(pos)
            current_positions[label] = pos

        for label, pos in current_positions.items():
            if _target_visible(pos, patient_coord, radius):
                found_by = label
                detection_step = step
                trimmed = {key: value[: step + 1] for key, value in positions.items()}
                return {
                    "positions": trimmed,
                    "found_by": found_by,
                    "detection_step": detection_step,
                }

    trimmed = {key: value[: detection_step + 1] for key, value in positions.items()}
    return {"positions": trimmed, "found_by": list(base_paths.keys())[0], "detection_step": detection_step}


def _pick_best_responder(scene: Scene, positions: dict[str, Coord], patient_coord: Coord) -> tuple[str, list[Coord]]:
    best_label = ""
    best_path: list[Coord] = []
    best_distance = float("inf")
    for label, coord in positions.items():
        route = energy_aware_path(scene, coord, patient_coord, max_required_altitude_m=MAX_DRONE_ALTITUDE_M)
        distance = _path_distance_m(route)
        if distance < best_distance:
            best_distance = distance
            best_label = label
            best_path = route
    return best_label, best_path


def _coverage_percent(scene: Scene, positions_by_drone: dict[str, list[Coord]]) -> float:
    side_cells = footprint_cells(SEARCH_ALTITUDE_M, MAVIC_3T_WIDE)
    if side_cells % 2 == 0:
        side_cells += 1
    radius = side_cells // 2

    covered: set[Coord] = set()
    searchable: set[Coord] = set()
    for y in range(scene.height):
        for x in range(scene.width):
            coord = (x, y)
            if coord in scene.no_fly_cells:
                continue
            if required_altitude_m(scene, coord) > MAX_DRONE_ALTITUDE_M:
                continue
            searchable.add(coord)

    for positions in positions_by_drone.values():
        for coord in positions:
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    cell = (coord[0] + dx, coord[1] + dy)
                    if cell in searchable:
                        covered.add(cell)
    if not searchable:
        return 0.0
    return 100.0 * len(covered) / len(searchable)


def _zone_for_base(label: str) -> str:
    return "west" if "west" in label.lower() else "east"


def _risk_score(scene: Scene, coord: Coord) -> float:
    score = 0.0
    score += required_altitude_m(scene, coord) / 10.0
    score += 3.0 if coord in scene.no_fly_cells else 0.0
    for no_fly in scene.no_fly_cells:
        if abs(no_fly[0] - coord[0]) <= 2 and abs(no_fly[1] - coord[1]) <= 2:
            score += 1.5
            break
    return score


def _target_visible(center: Coord, patient_coord: Coord, radius: int) -> bool:
    return abs(patient_coord[0] - center[0]) <= radius and abs(patient_coord[1] - center[1]) <= radius


def _patient_pixel(center: Coord, patient_coord: Coord, radius: int) -> tuple[int, int]:
    dx = patient_coord[0] - center[0]
    dy = patient_coord[1] - center[1]
    col = dx + radius
    row = dy + radius
    return (
        col * CAMERA_TILE_PX + CAMERA_TILE_PX // 2,
        row * CAMERA_TILE_PX + CAMERA_TILE_PX // 2,
    )


def _path_distance_m(path: list[Coord]) -> float:
    if len(path) < 2:
        return 0.0
    return sum(move_distance(path[idx - 1], path[idx]) for idx in range(1, len(path))) * CELL_SIZE_M


def _euclidean(a: Coord, b: Coord) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _drone_state(step_idx: int, detection_step: int, is_finder: bool) -> str:
    if step_idx <= 1:
        return "Ascending"
    if step_idx < detection_step:
        return "Searching"
    if step_idx == detection_step and is_finder:
        return "Detected target"
    if step_idx >= detection_step and not is_finder:
        return "Holding / support"
    return "Searching"


def _operator_state(step_idx: int, detection_step: int) -> str:
    if step_idx <= 1:
        return "Ascending"
    if step_idx < detection_step:
        return "Searching"
    if step_idx == detection_step:
        return "Detection event"
    return "Response handoff"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()
