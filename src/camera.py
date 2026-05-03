from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from uav_vln_capstone.src.schemas import Coord, Scene
from uav_vln_capstone.src.visual_styles import LANDMARK_VISUALS


@dataclass(frozen=True)
class CameraSpec:
    name: str
    sensor_mode: str
    horizontal_fov_deg: float
    image_width_px: int
    image_height_px: int
    equivalent_focal_length_mm: float
    min_focus_m: float


# Based on DJI Enterprise Mavic 3T wide and thermal camera specs.
MAVIC_3T_WIDE = CameraSpec(
    name="DJI Mavic 3T Wide",
    sensor_mode="RGB",
    horizontal_fov_deg=84.0,
    image_width_px=8000,
    image_height_px=6000,
    equivalent_focal_length_mm=24.0,
    min_focus_m=1.0,
)

MAVIC_3T_THERMAL = CameraSpec(
    name="DJI Mavic 3T Thermal",
    sensor_mode="Thermal",
    horizontal_fov_deg=61.0,
    image_width_px=640,
    image_height_px=512,
    equivalent_focal_length_mm=40.0,
    min_focus_m=5.0,
)

DEFAULT_ALTITUDE_M = 60.0
CELL_SIZE_M = 25.0
CAMERA_TILE_PX = 76

TERRAIN_COLORS = {
    "open": "#eef4ef",
    "blocked": "#eef4ef",
    "road": "#d7c2a4",
    "water": "#8ac7db",
}

LANDMARK_COLORS = {name: style["fill"] for name, style in LANDMARK_VISUALS.items()}


def ground_footprint_width_m(altitude_m: float, spec: CameraSpec) -> float:
    return 2 * altitude_m * math.tan(math.radians(spec.horizontal_fov_deg / 2))


def footprint_cells(altitude_m: float, spec: CameraSpec, cell_size_m: float = CELL_SIZE_M) -> int:
    cells = ground_footprint_width_m(altitude_m, spec) / cell_size_m
    return max(3, int(round(cells)))


def render_nadir_camera_view(
    scene: Scene,
    center: Coord,
    *,
    altitude_m: float = DEFAULT_ALTITUDE_M,
    spec: CameraSpec = MAVIC_3T_WIDE,
) -> Image.Image:
    side_cells = footprint_cells(altitude_m, spec)
    if side_cells % 2 == 0:
        side_cells += 1
    radius = side_cells // 2

    width = side_cells * CAMERA_TILE_PX
    legend_h = 74
    image = Image.new("RGB", (width, width + legend_h), "#f8fbf8")
    draw = ImageDraw.Draw(image)
    label_font = _font(18, bold=True)
    body_font = _font(15)

    cx, cy = center
    for row_idx, gy in enumerate(range(cy - radius, cy + radius + 1)):
        for col_idx, gx in enumerate(range(cx - radius, cx + radius + 1)):
            left = col_idx * CAMERA_TILE_PX
            top = row_idx * CAMERA_TILE_PX
            if 0 <= gx < scene.width and 0 <= gy < scene.height:
                terrain = scene.terrain[gy][gx]
                fill = TERRAIN_COLORS.get(terrain, TERRAIN_COLORS["open"])
                draw.rounded_rectangle(
                    [left + 2, top + 2, left + CAMERA_TILE_PX - 4, top + CAMERA_TILE_PX - 4],
                    radius=12,
                    fill=fill,
                    outline="#d8e1db",
                )
                for name, coord in scene.landmarks.items():
                    if coord == (gx, gy):
                        _draw_camera_landmark(draw, name, left, top)
                        break
                if (gx, gy) == scene.start:
                    draw.ellipse([left + 22, top + 22, left + CAMERA_TILE_PX - 24, top + CAMERA_TILE_PX - 24], outline="#173126", width=4)
            else:
                draw.rounded_rectangle(
                    [left + 2, top + 2, left + CAMERA_TILE_PX - 4, top + CAMERA_TILE_PX - 4],
                    radius=12,
                    fill="#cfd7d2",
                    outline="#d8e1db",
                )

    cross = width // 2
    draw.line([(cross, 0), (cross, width)], fill="#b11f1f", width=3)
    draw.line([(0, cross), (width, cross)], fill="#b11f1f", width=3)
    draw.text((16, width + 10), f"{spec.name} | Nadir view | Altitude {int(altitude_m)} m", fill="#173126", font=label_font)
    draw.text(
        (16, width + 40),
        f"Approx footprint: {ground_footprint_width_m(altitude_m, spec):.1f} m wide ({side_cells}x{side_cells} grid cells at {CELL_SIZE_M:.0f} m/cell)",
        fill="#456556",
        font=body_font,
    )
    return image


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


def _draw_camera_landmark(draw: ImageDraw.ImageDraw, name: str, left: int, top: int) -> None:
    kind = LANDMARK_VISUALS.get(name, {}).get("kind", "wide_rect")
    fill = LANDMARK_COLORS.get(name, "#4c7b67")
    outline = "white"
    cx = left + CAMERA_TILE_PX // 2
    cy = top + CAMERA_TILE_PX // 2

    if kind == "triangle":
        draw.polygon([(cx, cy - 22), (cx + 22, cy + 18), (cx - 22, cy + 18)], fill=fill, outline=outline)
    elif kind == "branched_long":
        draw.rounded_rectangle([cx - 13, cy - 28, cx + 13, cy + 28], radius=8, fill=fill, outline=outline, width=3)
        draw.rounded_rectangle([cx - 26, cy - 22, cx + 26, cy - 8], radius=6, fill=fill, outline=outline, width=2)
        draw.rounded_rectangle([cx - 26, cy + 8, cx + 26, cy + 22], radius=6, fill=fill, outline=outline, width=2)
    elif kind == "small_stair":
        draw.polygon([(cx, cy - 24), (cx + 17, cy - 8), (cx + 13, cy + 18), (cx - 13, cy + 18), (cx - 17, cy - 8)], fill=fill, outline=outline)
        draw.rectangle([cx - 7, cy + 18, cx + 7, cy + 26], fill="#dddcd7", outline=outline)
    elif kind == "window_rect":
        draw.rounded_rectangle([cx - 18, cy - 24, cx + 18, cy + 24], radius=7, fill=fill, outline=outline, width=3)
        for offset in (-14, -5, 5, 14):
            draw.line([(cx - 13, cy + offset), (cx + 13, cy + offset)], fill="#f4ddd4", width=2)
    elif kind == "square":
        draw.rounded_rectangle([cx - 21, cy - 21, cx + 21, cy + 21], radius=8, fill=fill, outline=outline, width=3)
    elif kind == "notched_block":
        draw.polygon([(cx - 20, cy - 20), (cx + 12, cy - 20), (cx + 20, cy - 9), (cx + 20, cy + 20), (cx - 20, cy + 20)], fill=fill, outline=outline)
    elif kind == "oval":
        draw.ellipse([cx - 24, cy - 16, cx + 24, cy + 16], fill=fill, outline=outline, width=3)
    elif kind == "courtyard":
        draw.rounded_rectangle([cx - 21, cy - 18, cx + 21, cy + 18], radius=7, fill=fill, outline=outline, width=3)
        draw.rectangle([cx - 8, cy - 7, cx + 8, cy + 7], fill="#eef4ef", outline=outline)
    elif kind == "field":
        draw.rounded_rectangle([cx - 26, cy - 18, cx + 26, cy + 18], radius=8, fill=fill, outline=outline, width=3)
        draw.line([(cx, cy - 16), (cx, cy + 16)], fill="#dceadf", width=2)
        draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], outline="#dceadf", width=2)
    elif kind == "trees":
        for dx, dy in [(-10, 6), (0, -8), (12, 8)]:
            draw.ellipse([cx + dx - 11, cy + dy - 11, cx + dx + 11, cy + dy + 11], fill=fill, outline=outline, width=2)
    elif kind == "antenna":
        draw.line([(cx, cy - 20), (cx, cy + 18)], fill=fill, width=4)
        draw.line([(cx - 12, cy + 18), (cx + 12, cy + 18)], fill=fill, width=3)
        draw.line([(cx - 8, cy + 8), (cx, cy - 4)], fill=fill, width=2)
        draw.line([(cx + 8, cy + 8), (cx, cy - 4)], fill=fill, width=2)
    elif kind == "parking":
        draw.rounded_rectangle([cx - 24, cy - 16, cx + 24, cy + 16], radius=6, fill=fill, outline=outline, width=3)
        for x in (-14, -4, 6, 16):
            draw.line([(cx + x, cy - 12), (cx + x, cy + 12)], fill="#d8dee2", width=2)
    elif kind == "pond":
        draw.pieslice([cx - 24, cy - 18, cx + 24, cy + 18], start=10, end=350, fill=fill, outline=outline)
    else:
        draw.rounded_rectangle([cx - 22, cy - 16, cx + 22, cy + 16], radius=7, fill=fill, outline=outline, width=3)
