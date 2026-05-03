from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from uav_vln_capstone.src.schemas import Coord, Scene
from uav_vln_capstone.src.visual_styles import LANDMARK_VISUALS


CELL = 44
SIDE_PADDING = 30
TOP_PADDING = 80
BOTTOM_PADDING = 30

COLORS = {
    "open": "#fbfcfa",
    "blocked": "#fbfcfa",
    "road": "#fbfcfa",
    "water": "#fbfcfa",
}

LANDMARK_COLORS = {name: style["fill"] for name, style in LANDMARK_VISUALS.items()}

SHORT_LABELS = {
    "beckerman recreation center": "BR",
    "kaplan hall": "KH",
    "bartels hall": "BH",
    "buckman hall": "BU",
    "dodds hall": "DH",
    "bergami center": "BC",
    "maxcy hall": "MH",
    "peterson library": "PL",
    "bsac": "BS",
    "bixler hall": "BX",
    "celentano hall": "CH",
    "zolad stadium": "ZS",
    "trees": "TR",
    "trees north": "TN",
    "trees central": "TC",
    "tree cluster east": "TE",
    "tree cluster south": "TS",
    "antenna": "AN",
    "antenna central": "A2",
    "antenna south": "A3",
    "parking lot": "PK",
}

GUIDANCE_LANDMARKS = {
    "trees",
    "trees north",
    "trees central",
    "tree cluster east",
    "tree cluster south",
    "antenna",
    "antenna central",
    "antenna south",
    "parking lot",
}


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


def _to_pixels(coord: Coord) -> tuple[int, int]:
    x, y = coord
    return SIDE_PADDING + x * CELL, TOP_PADDING + y * CELL


def render_scene(
    scene: Scene,
    predicted_path: list[Coord],
    optimal_path: list[Coord],
    show_goal: bool = True,
    focused_landmark: str | None = None,
    focused_base_label: str | None = None,
) -> Image.Image:
    width = scene.width * CELL + SIDE_PADDING * 2
    height = scene.height * CELL + TOP_PADDING + BOTTOM_PADDING
    image = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(image)

    title_font = _font(30, bold=True)
    subtitle_font = _font(16)
    axis_font = _font(13, bold=True)
    cell_font = _font(12)
    label_font = _font(16, bold=True)
    point_font = _font(15, bold=True)

    draw.text((SIDE_PADDING, 20), "Campus Rescue Search Simulation", fill="#183126", font=title_font)
    draw.text(
        (SIDE_PADDING, 54),
        "Operator view of the campus grid, medical bases, obstacles, and search paths.",
        fill="#5f675f",
        font=subtitle_font,
    )

    for y in range(scene.height):
        for x in range(scene.width):
            left, top = _to_pixels((x, y))
            draw.rounded_rectangle(
                [left, top, left + CELL - 3, top + CELL - 3],
                radius=8,
                fill="#ffffff",
                outline="#eef1ec",
            )
            if (x, y) in set(scene.no_fly_cells):
                draw.rounded_rectangle(
                    [left + 4, top + 4, left + CELL - 7, top + CELL - 7],
                    radius=8,
                    fill="#f8d9d9",
                    outline="#d96d6d",
                    width=2,
                )

    _draw_cafes(draw, scene.launch_pads, scene.start_label, focused_base_label)
    _draw_path(draw, optimal_path, "#d1a033", 6)
    _draw_path(draw, predicted_path, "#157e5c", 8)

    for name, coord in scene.landmarks.items():
        _draw_landmark_point(draw, name, coord, label_font, point_font, focused=name == focused_landmark)

    if show_goal:
        _draw_goal_marker(draw, scene.goal)

    _draw_map_key(draw, width)

    return image


def render_swarm_scene(
    scene: Scene,
    *,
    west_path: list[Coord],
    east_path: list[Coord],
    responder_path: list[Coord],
    patient_coord: Coord,
    patient_label: str,
    found_by: str,
    detection_positions: dict[str, Coord],
    current_west: Coord | None = None,
    current_east: Coord | None = None,
    show_patient: bool = True,
    focused_landmark: str | None = None,
    focused_base_label: str | None = None,
) -> Image.Image:
    image = render_scene(scene, [], [], show_goal=False, focused_landmark=focused_landmark, focused_base_label=focused_base_label)
    draw = ImageDraw.Draw(image)
    note_font = _font(15, bold=True)

    _draw_path(draw, west_path, "#0d8a63", 7)
    _draw_path(draw, east_path, "#2b6ed2", 7)
    _draw_path(draw, responder_path, "#d1a033", 6)

    for label, coord in detection_positions.items():
        left, top = _to_pixels(coord)
        cx = left + CELL // 2
        cy = top + CELL // 2
        color = "#0d8a63" if "west" in label.lower() else "#2b6ed2"
        draw.ellipse([cx - 16, cy - 16, cx + 16, cy + 16], outline=color, width=4)

    if current_west is not None:
        _draw_drone_marker(draw, current_west, "#0d8a63", "W")
    if current_east is not None:
        _draw_drone_marker(draw, current_east, "#2b6ed2", "E")

    if show_patient:
        _draw_patient_marker(draw, patient_coord)
        px, py = _to_pixels(patient_coord)
        draw.text((px + CELL // 2 + 14, py + CELL // 2 - 24), patient_label.title(), fill="#a01f1f", font=note_font)
    draw.text((SIDE_PADDING, TOP_PADDING - 34), f"West drone search", fill="#0d8a63", font=note_font)
    draw.text((SIDE_PADDING + 210, TOP_PADDING - 34), f"East drone search", fill="#2b6ed2", font=note_font)
    draw.text((SIDE_PADDING + 420, TOP_PADDING - 34), f"Responder route", fill="#d1a033", font=note_font)
    draw.text((SIDE_PADDING + 640, TOP_PADDING - 34), f"Patient found by {found_by}", fill="#183126", font=note_font)
    return image


def _draw_reference_labels(draw: ImageDraw.ImageDraw, scene: Scene, axis_font: ImageFont.ImageFont) -> None:
    # Road labels
    _text_at_cell(draw, (17, 2), "Boston Post Rd", axis_font, "#5a564f")
    _text_at_cell(draw, (33, 18), "Campbell Ave", axis_font, "#5a564f", vertical=True)
    _text_at_cell(draw, (28, 30), "Ruden St", axis_font, "#5a564f")


def _text_at_cell(
    draw: ImageDraw.ImageDraw,
    coord: Coord,
    text: str,
    font: ImageFont.ImageFont,
    fill: str,
    *,
    vertical: bool = False,
) -> None:
    left, top = _to_pixels(coord)
    if vertical:
        chars = "\n".join(text)
        draw.multiline_text((left + 10, top - 20), chars, fill=fill, font=font, spacing=-1, align="center")
        return
    bbox = draw.textbbox((0, 0), text, font=font)
    draw.text((left - (bbox[2] - bbox[0]) / 2, top - 8), text, fill=fill, font=font)


def _draw_landmark_point(
    draw: ImageDraw.ImageDraw,
    name: str,
    coord: Coord,
    label_font: ImageFont.ImageFont,
    point_font: ImageFont.ImageFont,
    *,
    focused: bool = False,
) -> None:
    left, top = _to_pixels(coord)
    cx = left + CELL // 2
    cy = top + CELL // 2
    fill = LANDMARK_COLORS.get(name, "#4c7b67")
    is_guidance = name in GUIDANCE_LANDMARKS
    radius = 18 if is_guidance else 13
    if focused:
        radius += 3

    if focused:
        draw.ellipse([cx - 27, cy - 27, cx + 27, cy + 27], outline="#efb449", width=4)

    if is_guidance:
        draw.ellipse([cx - radius - 7, cy - radius - 7, cx + radius + 7, cy + radius + 7], outline=fill, width=3)
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=fill, outline="white", width=3)
        short = SHORT_LABELS.get(name, "".join(part[0].upper() for part in name.split()[:2]))
        bbox = draw.textbbox((0, 0), short, font=point_font)
        draw.text((cx - (bbox[2] - bbox[0]) / 2, cy - (bbox[3] - bbox[1]) / 2 - 1), short, fill="white", font=point_font)
    else:
        _draw_building_icon(draw, name, cx, cy, fill, focused=focused)

    label = name.title()
    label_bbox = draw.textbbox((0, 0), label, font=label_font)
    label_x = max(12, cx - (label_bbox[2] - label_bbox[0]) / 2)
    label_y = top - 24
    if focused:
        draw.rounded_rectangle(
            [label_x - 7, label_y - 4, label_x + (label_bbox[2] - label_bbox[0]) + 7, label_y + (label_bbox[3] - label_bbox[1]) + 4],
            radius=10,
            fill="#183126",
            outline="#efb449",
            width=2,
        )
        draw.text((label_x, label_y), label, fill="white", font=label_font)
    else:
        draw.text((label_x, label_y), label, fill="#1f2823", font=label_font)


def _draw_building_icon(
    draw: ImageDraw.ImageDraw,
    name: str,
    cx: int,
    cy: int,
    fill: str,
    *,
    focused: bool,
) -> None:
    kind = LANDMARK_VISUALS.get(name, {}).get("kind", "wide_rect")
    outline = "#ffffff"
    if focused:
        draw.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], outline="#efb449", width=4)

    if kind == "triangle":
        points = [(cx, cy - 18), (cx + 18, cy + 14), (cx - 18, cy + 14)]
        draw.polygon(points, fill=fill, outline=outline)
    elif kind == "branched_long":
        draw.rounded_rectangle([cx - 12, cy - 24, cx + 12, cy + 24], radius=7, fill=fill, outline=outline, width=3)
        draw.rounded_rectangle([cx - 24, cy - 18, cx + 24, cy - 6], radius=5, fill=fill, outline=outline, width=2)
        draw.rounded_rectangle([cx - 24, cy + 6, cx + 24, cy + 18], radius=5, fill=fill, outline=outline, width=2)
    elif kind == "small_stair":
        points = [(cx, cy - 20), (cx + 15, cy - 7), (cx + 11, cy + 16), (cx - 11, cy + 16), (cx - 15, cy - 7)]
        draw.polygon(points, fill=fill, outline=outline)
        stair_fill = "#d9ddd8"
        draw.rectangle([cx - 5, cy + 16, cx + 5, cy + 22], fill=stair_fill, outline=outline)
        draw.line([(cx - 8, cy + 20), (cx + 8, cy + 20)], fill="#c3c8c2", width=2)
    elif kind == "window_rect":
        draw.rounded_rectangle([cx - 16, cy - 22, cx + 16, cy + 22], radius=6, fill=fill, outline=outline, width=3)
        for offset in (-12, -4, 4, 12):
            draw.line([(cx - 11, cy + offset), (cx + 11, cy + offset)], fill="#f5e5dc", width=2)
    elif kind == "square":
        draw.rounded_rectangle([cx - 18, cy - 18, cx + 18, cy + 18], radius=6, fill=fill, outline=outline, width=3)
    elif kind == "notched_block":
        points = [(cx - 18, cy - 18), (cx + 10, cy - 18), (cx + 18, cy - 8), (cx + 18, cy + 18), (cx - 18, cy + 18)]
        draw.polygon(points, fill=fill, outline=outline)
    elif kind == "oval":
        draw.ellipse([cx - 20, cy - 14, cx + 20, cy + 14], fill=fill, outline=outline, width=3)
    elif kind == "courtyard":
        draw.rounded_rectangle([cx - 19, cy - 16, cx + 19, cy + 16], radius=6, fill=fill, outline=outline, width=3)
        draw.rectangle([cx - 7, cy - 6, cx + 7, cy + 6], fill="#fbfcfa", outline=outline)
    elif kind == "field":
        draw.rounded_rectangle([cx - 22, cy - 14, cx + 22, cy + 14], radius=8, fill=fill, outline=outline, width=3)
        draw.line([(cx, cy - 12), (cx, cy + 12)], fill="#dceadf", width=2)
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], outline="#dceadf", width=2)
    else:
        draw.rounded_rectangle([cx - 19, cy - 14, cx + 19, cy + 14], radius=6, fill=fill, outline=outline, width=3)


def _draw_map_key(draw: ImageDraw.ImageDraw, image_width: int) -> None:
    key_font = _font(14, bold=True)
    note_font = _font(13)
    box_width = 420
    box_left = image_width - box_width - 24
    box_top = 18
    box_right = image_width - 24
    box_bottom = 108

    draw.rounded_rectangle(
        [box_left, box_top, box_right, box_bottom],
        radius=16,
        fill="#ffffff",
        outline="#dfe7df",
        width=2,
    )
    draw.text((box_left + 16, box_top + 12), "Map Key", fill="#183126", font=key_font)

    # Building target sample
    target_x = box_left + 26
    target_y = box_top + 46
    draw.ellipse([target_x - 12, target_y - 12, target_x + 12, target_y + 12], fill="#6f6764", outline="white", width=3)
    draw.text((box_left + 48, box_top + 36), "Building target", fill="#183126", font=note_font)
    draw.text((box_left + 48, box_top + 54), "Mission destination", fill="#5f675f", font=note_font)

    # Guidance sample
    guide_x = box_left + 170
    guide_y = box_top + 46
    draw.ellipse([guide_x - 19, guide_y - 19, guide_x + 19, guide_y + 19], outline="#4a9151", width=3)
    draw.ellipse([guide_x - 12, guide_y - 12, guide_x + 12, guide_y + 12], fill="#4a9151", outline="white", width=3)
    draw.text((box_left + 192, box_top + 36), "Guidance cue", fill="#183126", font=note_font)
    draw.text((box_left + 192, box_top + 54), "Pass / avoid landmark", fill="#5f675f", font=note_font)

    # Medical base sample
    launch_left = box_left + 318
    launch_top = box_top + 31
    draw.rounded_rectangle(
        [launch_left, launch_top, launch_left + 28, launch_top + 28],
        radius=10,
        fill="#7b4b2a",
        outline="#f3c37d",
        width=3,
    )
    launch_font = _font(14, bold=True)
    launch_bbox = draw.textbbox((0, 0), "B1", font=launch_font)
    draw.text(
        (launch_left + 14 - (launch_bbox[2] - launch_bbox[0]) / 2, launch_top + 14 - (launch_bbox[3] - launch_bbox[1]) / 2 - 1),
        "B1",
        fill="white",
        font=launch_font,
    )
    draw.text((box_left + 354, box_top + 36), "Medical base", fill="#183126", font=note_font)
    draw.text((box_left + 354, box_top + 54), "Response origin", fill="#5f675f", font=note_font)


def _draw_cafes(draw: ImageDraw.ImageDraw, launch_pads: dict[str, Coord], active_label: str, focused_base_label: str | None = None) -> None:
    for index, (label, coord) in enumerate(launch_pads.items(), start=1):
        _draw_cafe(draw, coord, cafe_number=index, active=label == active_label, focused=label == focused_base_label)


def _draw_cafe(draw: ImageDraw.ImageDraw, coord: Coord, *, cafe_number: int, active: bool, focused: bool) -> None:
    left, top = _to_pixels(coord)
    fill = "#7b4b2a" if active else "#a26a3b"
    outline = "#f3c37d" if active else "white"
    if focused:
        draw.ellipse([left - 4, top - 4, left + CELL + 2, top + CELL + 2], outline="#efb449", width=4)
    draw.rounded_rectangle([left + 7, top + 7, left + CELL - 10, top + CELL - 10], radius=12, fill=fill, outline=outline, width=3)
    label_font = _font(13, bold=True)
    text = f"B{cafe_number}"
    bbox = draw.textbbox((0, 0), text, font=label_font)
    draw.text((left + (CELL - (bbox[2] - bbox[0])) / 2, top + (CELL - (bbox[3] - bbox[1])) / 2 - 1), text, fill="white", font=label_font)


def _draw_goal_marker(draw: ImageDraw.ImageDraw, coord: Coord) -> None:
    left, top = _to_pixels(coord)
    cx = left + CELL // 2
    cy = top + CELL // 2
    draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline="#a01f1f", width=4)
    label_font = _font(15, bold=True)
    draw.text((cx + 11, cy - 22), "T", fill="#a01f1f", font=label_font)


def _draw_patient_marker(draw: ImageDraw.ImageDraw, coord: Coord) -> None:
    left, top = _to_pixels(coord)
    cx = left + CELL // 2
    cy = top + CELL // 2
    draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], outline="#d92a2a", width=4)
    draw.line([(cx - 11, cy), (cx + 11, cy)], fill="#d92a2a", width=4)
    draw.line([(cx, cy - 11), (cx, cy + 11)], fill="#d92a2a", width=4)


def _draw_drone_marker(draw: ImageDraw.ImageDraw, coord: Coord, color: str, label: str) -> None:
    left, top = _to_pixels(coord)
    cx = left + CELL // 2
    cy = top + CELL // 2
    draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=color, outline="white", width=3)
    font = _font(14, bold=True)
    bbox = draw.textbbox((0, 0), label, font=font)
    draw.text((cx - (bbox[2] - bbox[0]) / 2, cy - (bbox[3] - bbox[1]) / 2 - 1), label, fill="white", font=font)


def _draw_path(draw: ImageDraw.ImageDraw, path: list[Coord], color: str, width: int) -> None:
    if len(path) < 2:
        return
    points = []
    for x, y in path:
        left, top = _to_pixels((x, y))
        points.append((left + CELL // 2, top + CELL // 2))
    draw.line(points, fill=color, width=width, joint="curve")
