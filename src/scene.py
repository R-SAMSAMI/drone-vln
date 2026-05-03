from __future__ import annotations

from uav_vln_capstone.src.heights import landmark_height_m
from uav_vln_capstone.src.navigation import a_star_path
from uav_vln_capstone.src.schemas import Coord, Scene


DIFFICULTY_SETTINGS = {
    "simple": {"size": 28},
    "moderate": {"size": 34},
    "complex": {"size": 40},
}

BASE_LAYOUT_SIZE = 40

UNH_LANDMARKS = {
    "beckerman recreation center": (10, 14),
    "kaplan hall": (30, 14),
    "bartels hall": (24, 12),
    "buckman hall": (24, 16),
    "dodds hall": (30, 9),
    "bergami center": (28, 18),
    "maxcy hall": (18, 17),
    "peterson library": (21, 21),
    "bsac": (16, 21),
    "bixler hall": (14, 25),
    "celentano hall": (18, 29),
    "zolad stadium": (6, 25),
    "trees": (12, 8),
    "trees north": (21, 8),
    "trees central": (27, 16),
    "tree cluster east": (31, 21),
    "tree cluster south": (18, 31),
    "antenna": (33, 12),
    "antenna central": (25, 15),
    "antenna south": (14, 27),
    "parking lot": (6, 12),
}

TARGET_BUILDINGS = [
    "beckerman recreation center",
    "kaplan hall",
    "bartels hall",
    "buckman hall",
    "dodds hall",
    "bergami center",
    "maxcy hall",
    "peterson library",
    "bsac",
    "bixler hall",
    "celentano hall",
    "zolad stadium",
]

LAUNCH_PAD_LAYOUTS = {
    "Medical Base West": (4, 17),
    "Medical Base East": (31, 14),
}

DEFAULT_START_LABEL_BY_DIFFICULTY = {
    "simple": "Medical Base West",
    "moderate": "Medical Base West",
    "complex": "Medical Base East",
}

DEFAULT_ROUTES = {
    "simple": ["kaplan hall"],
    "moderate": ["bergami center"],
    "complex": ["celentano hall"],
}

LANDMARK_ALIASES = {
    "beckerman recreation center": ["beckerman", "recreation center"],
    "kaplan hall": ["kaplan"],
    "bartels hall": ["bartels"],
    "buckman hall": ["buckman"],
    "dodds hall": ["dodds"],
    "bergami center": ["bergami", "bergami center for science technology and innovation", "bergami center for science, technology, and innovation"],
    "maxcy hall": ["maxcy"],
    "peterson library": ["peterson", "library"],
    "bsac": ["bartels student activity center", "student activity center"],
    "bixler hall": ["bixler"],
    "celentano hall": ["celentano"],
    "zolad stadium": ["zolad", "stadium"],
    "trees": ["tree", "trees"],
    "trees north": ["north trees", "trees north"],
    "trees central": ["central trees", "trees central"],
    "tree cluster east": ["east trees", "tree cluster east"],
    "tree cluster south": ["south trees", "tree cluster south"],
    "antenna": ["antenna", "tower"],
    "antenna central": ["central antenna", "antenna central"],
    "antenna south": ["south antenna", "antenna south"],
    "parking lot": ["parking", "parking lot"],
}

VISUAL_TARGET_CUES = {
    "peterson library": [("grey", 1), ("gray", 1), ("triangular", 2), ("triangle", 2)],
    "maxcy hall": [("long", 1), ("branched", 2), ("branches", 2), ("branch", 2), ("red", 1), ("central", 1), ("center", 1)],
    "kaplan hall": [("small", 1), ("smaller", 1), ("red", 1), ("stairs", 2), ("stair", 2), ("below dodds", 3)],
    "dodds hall": [("big", 1), ("bigger", 1), ("large", 1), ("rectangle", 2), ("rectangular", 2), ("windows", 2), ("window", 2), ("red-orange", 2), ("orange", 1)],
    "bartels hall": [("food", 2), ("food services", 3), ("light grey", 2), ("light gray", 2), ("square", 2)],
    "bergami center": [("blue-gray", 2), ("blue gray", 2), ("grey-blue", 2), ("gray-blue", 2), ("modern", 1), ("east road", 2), ("east side", 1)],
}

LAUNCH_PAD_ALIASES = {
    "Medical Base West": ["medical base west", "west base", "base west", "emergency base west"],
    "Medical Base East": ["medical base east", "east base", "base east", "emergency base east"],
}


def build_scene(seed: int, difficulty: str) -> Scene:
    size = DIFFICULTY_SETTINGS[difficulty]["size"]
    terrain = [["open" for _ in range(size)] for _ in range(size)]

    _paint_unh_layout(terrain, size)
    landmarks = _scaled_landmarks(size)
    launch_pads = {name: _nearest_open_coord(terrain, _scale_coord(coord, size)) for name, coord in LAUNCH_PAD_LAYOUTS.items()}
    start_label = DEFAULT_START_LABEL_BY_DIFFICULTY[difficulty]
    start = launch_pads[start_label]

    route_names = DEFAULT_ROUTES[difficulty]
    goal_label = route_names[-1]
    goal = _nearest_open_coord(terrain, landmarks[goal_label])

    scene = Scene(
        seed=seed,
        difficulty=difficulty,
        width=size,
        height=size,
        terrain=terrain,
        no_fly_cells=_scaled_no_fly_zone(size),
        landmarks=landmarks,
        launch_pads=launch_pads,
        start_label=start_label,
        start=start,
        goal=goal,
        goal_label=goal_label,
        instruction="",
        referenced_landmarks=route_names,
        instruction_is_user_supplied=False,
    )

    first_leg = a_star_path(scene, start, landmarks[route_names[0]])
    second_leg = a_star_path(scene, landmarks[route_names[0]], goal)
    path = first_leg + second_leg[1:] if second_leg else first_leg
    scene.instruction = _build_instruction(scene, path, route_names)
    return scene


def apply_custom_instruction(scene: Scene, instruction: str) -> Scene:
    custom_instruction = instruction.strip()
    if not custom_instruction:
        return scene

    scene.instruction = custom_instruction
    launch_pad_label = infer_launch_pad_label(scene, custom_instruction)
    if launch_pad_label:
        scene = apply_launch_pad(scene, launch_pad_label)
    ordered_mentions = extract_landmark_mentions(scene, custom_instruction)
    scene.referenced_landmarks = ordered_mentions
    if ordered_mentions:
        scene.goal_label = ordered_mentions[-1]
        scene.goal = _nearest_open_coord(scene.terrain, scene.landmarks[ordered_mentions[-1]])
    scene.instruction_is_user_supplied = True
    return scene


def apply_launch_pad(scene: Scene, launch_pad_label: str) -> Scene:
    if launch_pad_label in scene.launch_pads:
        scene.start_label = launch_pad_label
        scene.start = scene.launch_pads[launch_pad_label]
    return scene


def apply_selected_target(scene: Scene, target_label: str) -> Scene:
    if target_label in scene.landmarks:
        scene.goal_label = target_label
        scene.goal = _nearest_open_coord(scene.terrain, scene.landmarks[target_label])
        scene.referenced_landmarks = [target_label]
        scene.instruction = f"Fly from {scene.start_label} to {target_label}."
        scene.instruction_is_user_supplied = False
    return scene


def extract_landmark_mentions(scene: Scene, instruction: str) -> list[str]:
    lowered = instruction.lower()
    found: list[tuple[int, str]] = []
    patterns = landmark_patterns(scene)
    for name, aliases in patterns.items():
        for alias in aliases:
            start = 0
            while True:
                idx = lowered.find(alias, start)
                if idx < 0:
                    break
                found.append((idx, name))
                start = idx + 1
    found.sort(key=lambda item: item[0])
    ordered_mentions = [name for _, name in found]
    collapsed: list[str] = []
    for name in ordered_mentions:
        if not collapsed or collapsed[-1] != name:
            collapsed.append(name)

    explicit_targets = [name for name in collapsed if name in TARGET_BUILDINGS]
    inferred_target = infer_visual_target(scene, instruction)
    if inferred_target and not explicit_targets:
        collapsed.append(inferred_target)
    return collapsed


def landmark_patterns(scene: Scene) -> dict[str, list[str]]:
    patterns: dict[str, list[str]] = {}
    for name in scene.landmarks:
        aliases = [name]
        aliases.extend(LANDMARK_ALIASES.get(name, []))
        patterns[name] = sorted(set(alias.lower() for alias in aliases), key=len, reverse=True)
    return patterns


def infer_visual_target(scene: Scene, instruction: str) -> str | None:
    lowered = instruction.lower()
    best_name: str | None = None
    best_score = 0
    tie = False

    for name in TARGET_BUILDINGS:
        if name not in scene.landmarks:
            continue
        cues = VISUAL_TARGET_CUES.get(name, [])
        score = sum(weight for phrase, weight in cues if phrase in lowered)
        if score > best_score:
            best_name = name
            best_score = score
            tie = False
        elif score == best_score and score > 0:
            tie = True

    if tie or best_score < 2:
        return None
    return best_name


def infer_launch_pad_label(scene: Scene, instruction: str) -> str | None:
    lowered = instruction.lower()
    best_label: str | None = None
    best_index = len(lowered) + 1

    for label in scene.launch_pads:
        aliases = LAUNCH_PAD_ALIASES.get(label, [])
        for alias in aliases:
            idx = lowered.find(alias)
            if idx >= 0 and idx < best_index:
                best_label = label
                best_index = idx

    return best_label




def _scaled_landmarks(size: int) -> dict[str, Coord]:
    return {name: _scale_coord(coord, size) for name, coord in UNH_LANDMARKS.items()}


def _scale_coord(coord: Coord, size: int) -> Coord:
    x = round(coord[0] * (size - 1) / (BASE_LAYOUT_SIZE - 1))
    y = round(coord[1] * (size - 1) / (BASE_LAYOUT_SIZE - 1))
    return x, y


def _paint_unh_layout(terrain: list[list[str]], size: int) -> None:
    def fill_rect(x1: int, y1: int, x2: int, y2: int, value: str) -> None:
        sx1, sy1 = _scale_coord((x1, y1), size)
        sx2, sy2 = _scale_coord((x2, y2), size)
        for y in range(min(sy1, sy2), max(sy1, sy2) + 1):
            for x in range(min(sx1, sx2), max(sx1, sx2) + 1):
                terrain[y][x] = value

    def fill_line(x1: int, y1: int, x2: int, y2: int, width: int, value: str) -> None:
        sx1, sy1 = _scale_coord((x1, y1), size)
        sx2, sy2 = _scale_coord((x2, y2), size)
        if sy1 == sy2:
            for y in range(max(0, sy1 - width), min(size, sy1 + width + 1)):
                for x in range(min(sx1, sx2), max(sx1, sx2) + 1):
                    terrain[y][x] = value
        elif sx1 == sx2:
            for x in range(max(0, sx1 - width), min(size, sx1 + width + 1)):
                for y in range(min(sy1, sy2), max(sy1, sy2) + 1):
                    terrain[y][x] = value

    # Main surrounding roads.
    fill_line(1, 6, 38, 3, 1, "road")
    fill_line(34, 4, 34, 34, 1, "road")
    fill_line(19, 31, 38, 31, 1, "road")

    # Internal campus roads.
    fill_line(6, 13, 28, 11, 1, "road")
    fill_line(8, 18, 30, 18, 1, "road")
    fill_line(14, 9, 14, 23, 1, "road")
    fill_line(27, 10, 27, 26, 1, "road")
    fill_line(23, 14, 26, 27, 1, "road")

    # Parking and paved areas.
    fill_rect(4, 10, 8, 15, "road")
    fill_rect(20, 8, 25, 12, "road")
    fill_rect(24, 24, 31, 29, "road")
    fill_rect(20, 26, 23, 30, "road")

    # Building footprints / no-fly structures aligned to the screenshots.
    for rect in [
        (8, 12, 12, 16),   # Beckerman
        (13, 10, 15, 13),  # Kaplan
        (22, 11, 26, 13),  # Bartels
        (22, 15, 26, 18),  # Buckman
        (27, 15, 30, 20),  # Bergami
        (17, 14, 20, 19),  # Maxcy
        (20, 20, 23, 23),  # Peterson Library
        (14, 19, 17, 22),  # BSAC
        (13, 24, 15, 27),  # Bixler
        (16, 28, 20, 31),  # Celentano
        (3, 23, 9, 27),    # Zolad Stadium zone
    ]:
        fill_rect(*rect, "blocked")

    # Greens / quads.
    fill_rect(16, 12, 28, 24, "open")
    fill_rect(10, 22, 18, 29, "open")
    fill_rect(1, 22, 9, 29, "open")

    # Small reflecting pool / landscape element by the field side.
    fill_rect(11, 20, 13, 22, "water")


def _scaled_no_fly_zone(size: int) -> list[Coord]:
    cells: list[Coord] = []
    sx1, sy1 = _scale_coord((0, 21), size)
    sx2, sy2 = _scale_coord((11, 30), size)
    for y in range(min(sy1, sy2), max(sy1, sy2) + 1):
        for x in range(min(sx1, sx2), max(sx1, sx2) + 1):
            cells.append((x, y))
    return cells


def _nearest_open_coord(terrain: list[list[str]], coord: Coord) -> Coord:
    height = len(terrain)
    width = len(terrain[0]) if height else 0
    x, y = coord
    if 0 <= x < width and 0 <= y < height and terrain[y][x] != "blocked":
        return coord

    for radius in range(1, 5):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and terrain[ny][nx] != "blocked":
                    return nx, ny

    return coord


def _build_instruction(scene: Scene, path: list[Coord], referenced_landmarks: list[str]) -> str:
    target = referenced_landmarks[-1] if referenced_landmarks else "the campus target"
    if scene.difficulty == "simple":
        return f"Fly from the launch pad to {target}."
    if scene.difficulty == "moderate":
        return f"Navigate across the UNH-style campus scene and reach {target}."
    return f"Use the campus map to identify {target} and then fly to it by the shortest feasible route."
