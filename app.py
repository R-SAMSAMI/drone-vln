from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import sys

import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uav_vln_capstone.src.camera import MAVIC_3T_WIDE, footprint_cells, ground_footprint_width_m, render_nadir_camera_view
from uav_vln_capstone.src.heights import landmark_height_m
from uav_vln_capstone.src.rendering import render_scene, render_swarm_scene
from uav_vln_capstone.src.scene import TARGET_BUILDINGS, build_scene
from uav_vln_capstone.src.swarm import (
    ALGORITHMS,
    MAX_DRONE_ALTITUDE_M,
    SEARCH_ALTITUDE_M,
    build_operator_gif,
    parse_search_hint,
    run_swarm_search,
    run_swarm_search_summary,
)
from uav_vln_capstone.src.visual_styles import LANDMARK_VISUALS

load_dotenv()


def render_animated_gif(gif_bytes: bytes, *, width: str = "100%") -> None:
    payload = base64.b64encode(gif_bytes).decode("ascii")
    st.markdown(
        f'<img src="data:image/gif;base64,{payload}" style="width:{width}; border-radius: 16px; display:block;" />',
        unsafe_allow_html=True,
    )


def visible_landmarks_from(coord, altitude_m: float) -> list[str]:
    side_cells = footprint_cells(altitude_m, MAVIC_3T_WIDE)
    if side_cells % 2 == 0:
        side_cells += 1
    radius = side_cells // 2
    visible = []
    for name, landmark_coord in base_scene.landmarks.items():
        if abs(landmark_coord[0] - coord[0]) <= radius and abs(landmark_coord[1] - coord[1]) <= radius:
            visible.append(name.title())
    return sorted(visible)


def telemetry_html(title: str, value: str) -> str:
    return (
        f'<div class="telemetry-pill">'
        f'<div class="telemetry-title">{title}</div>'
        f'<div class="telemetry-value">{value}</div>'
        f'</div>'
    )


def _ui_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


def build_synced_algorithm_gif(scene, results_by_algorithm: dict[str, object]) -> bytes:
    ordered = [(name, results_by_algorithm[name]) for name in ALGORITHMS if name in results_by_algorithm]
    if not ordered:
        return b""

    panel_images = []
    for _, result in ordered:
        west = next(replay for replay in result.drone_replays if "west" in replay.label.lower())
        east = next(replay for replay in result.drone_replays if "east" in replay.label.lower())
        panel = render_swarm_scene(
            scene,
            west_path=west.positions[:1],
            east_path=east.positions[:1],
            responder_path=[],
            patient_coord=result.patient_coord,
            patient_label=result.patient_label,
            found_by=result.found_by,
            detection_positions={west.label: west.positions[0], east.label: east.positions[0]},
            current_west=west.positions[0],
            current_east=east.positions[0],
            show_patient=False,
        )
        panel.thumbnail((440, 320))
        panel_images.append(panel)

    panel_w = panel_images[0].size[0]
    panel_h = panel_images[0].size[1]
    gap = 20
    title_h = 50
    footer_h = 26
    canvas_w = panel_w * len(ordered) + gap * (len(ordered) - 1)
    canvas_h = title_h + panel_h + footer_h
    title_font = _ui_font(22, bold=True)
    body_font = _ui_font(15)

    max_search_frames = max(result.detection_step + 1 for _, result in ordered)
    frames: list[Image.Image] = []
    for step in range(max_search_frames):
        canvas = Image.new("RGBA", (canvas_w, canvas_h), (255, 255, 255, 0))
        draw = ImageDraw.Draw(canvas)
        for idx, (algorithm, result) in enumerate(ordered):
            west = next(replay for replay in result.drone_replays if "west" in replay.label.lower())
            east = next(replay for replay in result.drone_replays if "east" in replay.label.lower())
            west_partial = west.positions[: min(step + 1, len(west.positions))]
            east_partial = east.positions[: min(step + 1, len(east.positions))]
            panel = render_swarm_scene(
                scene,
                west_path=west_partial,
                east_path=east_partial,
                responder_path=[],
                patient_coord=result.patient_coord,
                patient_label=result.patient_label,
                found_by=result.found_by,
                detection_positions={west.label: west_partial[-1], east.label: east_partial[-1]},
                current_west=west_partial[-1],
                current_east=east_partial[-1],
                show_patient=step >= result.detection_step,
            ).convert("RGBA")
            panel.thumbnail((panel_w, panel_h))
            left = idx * (panel_w + gap)
            canvas.alpha_composite(panel, dest=(left, title_h))
            draw.rounded_rectangle([left + 10, 8, left + panel_w - 10, 40], radius=12, fill=(24, 49, 38, 215))
            draw.text((left + 24, 16), algorithm, fill="white", font=title_font)
            draw.text(
                (left + 16, title_h + panel_h + 2),
                f"Step {min(step + 1, result.detection_step + 1)} / {result.detection_step + 1}",
                fill="#456556",
                font=body_font,
            )
        frames.append(canvas.convert("P", palette=Image.ADAPTIVE))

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

st.set_page_config(
    page_title="Capstone | Drone Vision-Language Navigation",
    page_icon=":rotating_light:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {
        --bg: #edf4ee;
        --panel: rgba(255, 255, 255, 0.88);
        --panel-strong: rgba(247, 251, 247, 0.96);
        --ink: #183126;
        --muted: #547062;
        --accent: #1d7a5a;
        --accent-2: #a26a3b;
        --line: rgba(24, 49, 38, 0.10);
        --shadow: 0 16px 40px rgba(24, 49, 38, 0.12);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(29, 122, 90, 0.18), transparent 22%),
            radial-gradient(circle at bottom right, rgba(162, 106, 59, 0.14), transparent 24%),
            linear-gradient(180deg, #f6fbf7 0%, var(--bg) 100%);
        color: var(--ink);
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .block-container {
        max-width: 96vw;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: var(--ink);
        letter-spacing: -0.02em;
    }

    .hero, .panel {
        border-radius: 26px;
        border: 1px solid var(--line);
        box-shadow: var(--shadow);
    }

    .hero {
        background: linear-gradient(135deg, rgba(250,255,251,0.96), rgba(235,244,238,0.92));
        padding: 1.8rem;
        margin-bottom: 1.2rem;
        overflow: hidden;
    }

    .panel {
        background: var(--panel);
        padding: 1rem 1.1rem 0.9rem 1.1rem;
    }

    .panel-strong {
        background: var(--panel-strong);
    }

    .eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.78rem;
        font-weight: 700;
        color: var(--accent);
        margin-bottom: 0.55rem;
    }

    .hero-title {
        font-size: 3rem;
        line-height: 1;
        margin-bottom: 0.7rem;
        max-width: 860px;
    }

    .hero-copy {
        color: var(--muted);
        max-width: 920px;
        margin-bottom: 1rem;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
    }

    .chip {
        background: rgba(29, 122, 90, 0.08);
        border: 1px solid rgba(29, 122, 90, 0.16);
        color: var(--accent);
        border-radius: 999px;
        padding: 0.45rem 0.8rem;
        font-size: 0.88rem;
        font-weight: 600;
    }

    .section-note {
        color: var(--muted);
        margin-top: -0.2rem;
        margin-bottom: 0.8rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, var(--accent), #259d74) !important;
        color: white !important;
        border: none !important;
        border-radius: 16px !important;
        font-weight: 700 !important;
        box-shadow: 0 10px 24px rgba(29, 122, 90, 0.22);
    }

    .legend-card {
        background: rgba(255,255,255,0.92);
        border: 1px solid rgba(24, 49, 38, 0.10);
        border-radius: 18px;
        padding: 0.85rem 0.95rem;
        min-height: 82px;
        margin-bottom: 0.7rem;
    }

    .legend-swatch {
        width: 18px;
        height: 18px;
        border-radius: 999px;
        border: 2px solid rgba(255,255,255,0.95);
        box-shadow: 0 0 0 1px rgba(24, 49, 38, 0.14);
        display: inline-block;
        margin-right: 0.6rem;
        vertical-align: middle;
    }

    .legend-name {
        font-weight: 700;
        color: var(--ink);
        line-height: 1.15;
        margin-bottom: 0.18rem;
        text-transform: capitalize;
    }

    .legend-meta {
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.2;
    }

    .legend-section-title {
        font-weight: 700;
        color: var(--ink);
        margin: 0.5rem 0 0.6rem 0;
    }

    .mini-panel {
        background: rgba(255,255,255,0.92);
        border: 1px solid rgba(24, 49, 38, 0.10);
        border-radius: 18px;
        padding: 0.85rem 0.95rem;
        min-height: 120px;
    }

    .mini-title {
        font-weight: 700;
        color: var(--ink);
        margin-bottom: 0.45rem;
    }

    .mini-copy {
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.35;
    }

    .building-grid-title {
        font-weight: 700;
        color: var(--ink);
        margin: 0.35rem 0 0.65rem 0;
    }

    .obstacle-grid-title {
        font-weight: 700;
        color: #8f2e2e;
        margin: 0.7rem 0 0.65rem 0;
    }

    .obstacle-card {
        background: rgba(255,245,245,0.96);
        border: 1px solid rgba(187, 77, 77, 0.18);
        border-radius: 18px;
        padding: 0.85rem 0.95rem;
        min-height: 82px;
        margin-bottom: 0.7rem;
    }

    .camera-panel {
        background: rgba(255,255,255,0.94);
        border: 1px solid rgba(24, 49, 38, 0.10);
        border-radius: 20px;
        padding: 0.85rem 0.95rem 1rem 0.95rem;
        margin-bottom: 0.8rem;
    }

    .telemetry-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.55rem;
        margin-top: 0.7rem;
    }

    .telemetry-pill {
        background: rgba(237, 244, 238, 0.92);
        border: 1px solid rgba(24, 49, 38, 0.08);
        border-radius: 14px;
        padding: 0.55rem 0.7rem;
    }

    .telemetry-title {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.18rem;
    }

    .telemetry-value {
        color: var(--ink);
        font-size: 0.95rem;
        font-weight: 700;
        line-height: 1.2;
    }

    .camera-note {
        color: var(--muted);
        font-size: 0.92rem;
        line-height: 1.35;
        margin-top: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
        <div class="eyebrow">Capstone | Drone Vision-Language Navigation</div>
        <div class="hero-title">Cooperative Rescue Search</div>
        <div class="hero-copy">
            Two rescue drones launch from opposite sides of a campus environment, use vision and language hints to search for an unknown rescue target,
            and hand off the final response to the best-positioned drone once the target is found.
        </div>
        <div class="chip-row">
            <div class="chip">Two-Drone Swarm</div>
            <div class="chip">Vision-Language Navigation</div>
            <div class="chip">Sector / Spiral / Risk-Aware</div>
            <div class="chip">Nadir Camera</div>
            <div class="chip">Rescue Handoff</div>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

seed = 7
difficulty = "moderate"

if "base_scene" not in st.session_state:
    st.session_state.base_scene = None
if "scene_signature" not in st.session_state:
    st.session_state.scene_signature = None
if "focused_landmark" not in st.session_state:
    st.session_state.focused_landmark = None
if "focused_base_label" not in st.session_state:
    st.session_state.focused_base_label = None

scene_signature = (int(seed), difficulty)
if st.session_state.scene_signature != scene_signature or st.session_state.base_scene is None:
    st.session_state.base_scene = build_scene(seed=int(seed), difficulty=difficulty)
    st.session_state.scene_signature = scene_signature
    st.session_state.focused_landmark = None
    st.session_state.focused_base_label = None

base_scene = st.session_state.base_scene
patient_options = [name for name in TARGET_BUILDINGS if name in base_scene.landmarks and name != "zolad stadium"]

st.markdown('<div class="panel panel-strong">', unsafe_allow_html=True)
st.subheader("Step 1: Review Search Map")
st.markdown(
    '<div class="section-note">The operator can see the campus map, rescue bases, obstacles, and the evaluation target. The drones only see local nadir camera observations during search.</div>',
    unsafe_allow_html=True,
)
preview_image = render_scene(
    base_scene,
    [],
    [],
    show_goal=False,
    focused_landmark=st.session_state.focused_landmark,
    focused_base_label=st.session_state.focused_base_label,
)
preview_buffer = BytesIO()
preview_image.save(preview_buffer, format="PNG")
st.image(preview_buffer.getvalue(), use_container_width=True)

top_row = st.columns([1, 1, 0.8, 0.8], gap="small")
with top_row[0]:
    st.markdown('<div class="mini-title">Rescue Base</div>', unsafe_allow_html=True)
    name, coord = list(base_scene.launch_pads.items())[0]
    if st.button(f"Base 1: {name}", key=f"focus_base_{name}", use_container_width=True):
        st.session_state.focused_base_label = name
        st.session_state.focused_landmark = None
        st.rerun()
    st.caption(f"Coord {coord}")

with top_row[1]:
    st.markdown('<div class="mini-title">Rescue Base</div>', unsafe_allow_html=True)
    name, coord = list(base_scene.launch_pads.items())[1]
    if st.button(f"Base 2: {name}", key=f"focus_base_{name}", use_container_width=True):
        st.session_state.focused_base_label = name
        st.session_state.focused_landmark = None
        st.rerun()
    st.caption(f"Coord {coord}")
    if st.button("Reset map highlight", key="clear_map_focus", use_container_width=True):
        st.session_state.focused_base_label = None
        st.session_state.focused_landmark = None
        st.rerun()

with top_row[2]:
    st.markdown(
        """
        <div class="mini-panel">
            <div class="mini-title">No-Fly Zone</div>
            <div class="mini-copy">Zolad Stadium is a hard no-fly zone. Building and tree height can force rerouting or altitude changes.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_row[3]:
    st.markdown(
        """
        <div class="mini-panel">
            <div class="mini-title">Search Logic</div>
            <div class="mini-copy">The rescue target is hidden from both drones and is only confirmed when it enters the local nadir camera footprint.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

building_names = [name for name in TARGET_BUILDINGS if name in base_scene.landmarks and name != "zolad stadium"]
obstacle_names = [name for name in base_scene.landmarks if name not in building_names]

def render_focus_cards(names: list[str], prefix: str, cols_count: int = 3) -> None:
    cols = st.columns(cols_count, gap="small")
    for idx, name in enumerate(names):
        coord = base_scene.landmarks[name]
        color = LANDMARK_VISUALS.get(name, {}).get("fill", "#6f7b83")
        with cols[idx % cols_count]:
            st.markdown(
                f"""
                <div class="legend-card">
                    <div>
                        <span class="legend-swatch" style="background:{color};"></span>
                        <span class="legend-name">{name.title()}</span>
                    </div>
                    <div class="legend-meta">Coord {coord} | Height {landmark_height_m(name):.0f} m</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Focus {name.title()}", key=f"{prefix}_{name}", use_container_width=True):
                st.session_state.focused_landmark = name
                st.session_state.focused_base_label = None
                st.rerun()

st.markdown('<div class="building-grid-title">Campus Buildings</div>', unsafe_allow_html=True)
render_focus_cards(building_names, "building_focus", cols_count=3)

def render_obstacle_cards(names: list[str], prefix: str, cols_count: int = 3) -> None:
    cols = st.columns(cols_count, gap="small")
    for idx, name in enumerate(names):
        coord = base_scene.landmarks[name]
        color = LANDMARK_VISUALS.get(name, {}).get("fill", "#7c4c9b")
        with cols[idx % cols_count]:
            st.markdown(
                f"""
                <div class="obstacle-card">
                    <div>
                        <span class="legend-swatch" style="background:{color};"></span>
                        <span class="legend-name">{name.title()}</span>
                    </div>
                    <div class="legend-meta">Coord {coord} | Height {landmark_height_m(name):.0f} m</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Focus {name.title()}", key=f"{prefix}_{name}", use_container_width=True):
                st.session_state.focused_landmark = name
                st.session_state.focused_base_label = None
                st.rerun()

st.markdown('<div class="obstacle-grid-title">Obstacle Cues</div>', unsafe_allow_html=True)
render_obstacle_cards(obstacle_names, "obstacle_focus", cols_count=3)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.subheader("Search Algorithm")
selected_algorithm = st.radio("Choose the detailed replay algorithm", ALGORITHMS, horizontal=True, label_visibility="collapsed")
st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.subheader("Step 2: Define the Hidden Rescue Scenario")
st.markdown(
    '<div class="section-note">Choose where the patient actually is, then optionally give a language clue like “near Maxcy Hall” or “south of Bartels Hall.” The drones still must search visually, but the hint biases where they look first.</div>',
    unsafe_allow_html=True,
)
patient_label = st.selectbox("Hidden rescue target site", patient_options, index=patient_options.index("peterson library") if "peterson library" in patient_options else 0)
language_hint = st.text_area(
    "Optional language hint",
    height=90,
    placeholder="Example: The rescue target may be near Maxcy Hall on the south side of campus.",
)
run_button = st.button("Step 3: Run Search Mission", type="primary", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="panel">', unsafe_allow_html=True)
st.subheader("Drone Camera Model")
st.markdown(
    '<div class="section-note">These base snapshots show the drone-facing nadir view before launch. The image is unlabeled; the useful context sits beside it so the frame stays readable.</div>',
    unsafe_allow_html=True,
)
base_cols = st.columns(2, gap="large")
for col, (label, coord) in zip(base_cols, base_scene.launch_pads.items()):
    with col:
        view = render_nadir_camera_view(base_scene, coord, altitude_m=SEARCH_ALTITUDE_M, spec=MAVIC_3T_WIDE)
        buffer = BytesIO()
        view.save(buffer, format="PNG")
        visible = visible_landmarks_from(coord, SEARCH_ALTITUDE_M)
        st.markdown('<div class="camera-panel">', unsafe_allow_html=True)
        st.markdown(f"**{label}**")
        st.image(buffer.getvalue(), use_container_width=True)
        st.markdown(
            f"""
<div class="telemetry-grid">
    {telemetry_html("Search Altitude", f"{SEARCH_ALTITUDE_M:.0f} m")}
    {telemetry_html("Footprint", f"{ground_footprint_width_m(SEARCH_ALTITUDE_M, MAVIC_3T_WIDE):.1f} m")}
    {telemetry_html("Base Coord", str(coord))}
    {telemetry_html("Visible Landmarks", ", ".join(visible[:3]) if visible else "Open search area")}
</div>
<div class="camera-note">
    The live search GIF uses this same nadir view, but detection only happens when the hidden rescue target enters the camera footprint.
</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

if run_button:
    hint_preview = parse_search_hint(base_scene, language_hint)
    all_results = {algorithm: run_swarm_search_summary(base_scene, patient_label, algorithm, language_hint) for algorithm in ALGORITHMS}

    detail_algorithm = st.radio("Detailed replay view", ALGORITHMS, horizontal=True)
    result = run_swarm_search(base_scene, patient_label, detail_algorithm, language_hint)
    baseline_result = run_swarm_search_summary(base_scene, patient_label, detail_algorithm, "")
    west_replay = next(replay for replay in result.drone_replays if "west" in replay.label.lower())
    east_replay = next(replay for replay in result.drone_replays if "east" in replay.label.lower())
    detection_delta_s = baseline_result.detection_time_s - result.detection_time_s

    comparison_rows = []
    for algorithm, item in all_results.items():
        comparison_rows.append(
            {
                "Algorithm": algorithm,
                "Found by": item.found_by,
                "Detection time (min)": round(item.detection_time_s / 60.0, 2),
                "Coverage before detection (%)": item.coverage_pct,
                "Responder": item.responder_label,
                "Responder ETA (s)": item.responder_eta_s,
            }
        )

    top_left, top_mid, top_right, top_fourth = st.columns([1, 1, 1, 1], gap="large")
    with top_left:
        st.markdown('<div class="panel panel-strong">', unsafe_allow_html=True)
        st.subheader("Mission Outcome")
        st.write(f"**Hidden rescue target site:** {result.patient_label}")
        st.write(f"**Selected search algorithm:** {result.algorithm}")
        st.write(f"**Target found by:** {result.found_by}")
        st.write(f"**Detection step:** {result.detection_step + 1}")
        st.write(f"**Detection time:** {result.detection_time_s / 60.0:.2f} min")
        st.markdown("</div>", unsafe_allow_html=True)
    with top_mid:
        st.markdown('<div class="panel panel-strong">', unsafe_allow_html=True)
        st.subheader("Language Guidance")
        st.write(f"**Hint text:** {language_hint.strip() if language_hint.strip() else 'None'}")
        st.write(f"**Parsed hint:** {hint_preview.summary}")
        if language_hint.strip():
            st.write(f"**Detection time without hint:** {baseline_result.detection_time_s / 60.0:.2f} min")
            st.write(f"**Detection improvement:** {detection_delta_s / 60.0:+.2f} min")
        else:
            st.write("**Comparison:** No language hint was used in this run.")
        st.markdown("</div>", unsafe_allow_html=True)
    with top_right:
        st.markdown('<div class="panel panel-strong">', unsafe_allow_html=True)
        st.subheader("Coverage and Constraints")
        st.write(f"**Search altitude:** {SEARCH_ALTITUDE_M:.0f} m")
        st.write(f"**Max allowed altitude:** {MAX_DRONE_ALTITUDE_M:.0f} m")
        st.write(f"**Camera footprint:** {ground_footprint_width_m(SEARCH_ALTITUDE_M, MAVIC_3T_WIDE):.1f} m")
        st.write(f"**Coverage before detection:** {result.coverage_pct:.1f}%")
        st.markdown("</div>", unsafe_allow_html=True)
    with top_fourth:
        st.markdown('<div class="panel panel-strong">', unsafe_allow_html=True)
        st.subheader("Response Handoff")
        st.write(f"**Chosen responder:** {result.responder_label}")
        st.write(f"**Responder distance:** {result.responder_distance_m:.1f} m")
        st.write(f"**Responder ETA:** {result.responder_eta_s:.1f} s")
        st.write("**Why this matters:** One drone may detect the rescue target first, but the other may be better positioned to deliver aid.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Algorithm Comparison")
    st.markdown(
        '<div class="section-note">All three search algorithms are evaluated against the same hidden rescue scenario and the same language hint so you can compare detection speed, coverage, and handoff behavior.</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)
    synced_gif = build_synced_algorithm_gif(base_scene, all_results)
    render_animated_gif(synced_gif)
    compare_cols = st.columns(3, gap="medium")
    for col, algorithm in zip(compare_cols, ALGORITHMS):
        summary = all_results[algorithm]
        with col:
            st.markdown(f"**{algorithm}**")
            st.caption(
                f"Found by {summary.found_by} | Detection {summary.detection_time_s / 60.0:.2f} min | Responder {summary.responder_label}"
            )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Operator Mission Replay")
    st.markdown(
        '<div class="section-note">This animated operator replay shows the drones moving across campus in real time. Green is the west-drone search path, blue is the east-drone search path, gold is the final responder route, and the red cross is the rescue target revealed after detection.</div>',
        unsafe_allow_html=True,
    )
    render_animated_gif(result.operator_gif_bytes)
    st.caption("Animated operator-map replay")
    operator_image = render_swarm_scene(
        base_scene,
        west_path=west_replay.positions,
        east_path=east_replay.positions,
        responder_path=result.responder_route,
        patient_coord=result.patient_coord,
        patient_label=result.patient_label,
        found_by=result.found_by,
        detection_positions=result.detection_positions,
        focused_landmark=st.session_state.focused_landmark,
        focused_base_label=st.session_state.focused_base_label,
    )
    operator_buffer = BytesIO()
    operator_image.save(operator_buffer, format="PNG")
    st.image(operator_buffer.getvalue(), use_container_width=True)
    st.caption("Final operator-map state")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Drone Search Videos")
    st.markdown(
        '<div class="section-note">These animated nadir-view replays show each drone searching until the mission reaches detection. The GIF itself stays visually clean, and the search state details are listed directly under each feed.</div>',
        unsafe_allow_html=True,
    )
    video_cols = st.columns(2, gap="large")
    for col, replay in zip(video_cols, [west_replay, east_replay]):
        with col:
            st.markdown(f"**{replay.label}**")
            render_animated_gif(replay.gif_bytes)
            state_line = "Detected target" if replay.label == result.found_by else "Holding / support after other drone detected target"
            visible_end = visible_landmarks_from(replay.positions[-1], SEARCH_ALTITUDE_M)
            st.markdown(
                f"""
<div class="telemetry-grid" style="margin-top:0.8rem;">
    {telemetry_html("Final State", state_line)}
    {telemetry_html("Final Position", str(replay.positions[-1]))}
    {telemetry_html("Search Distance", f"{replay.search_distance_m:.1f} m")}
    {telemetry_html("Visible Landmarks", ", ".join(visible_end[:3]) if visible_end else "Open search area")}
</div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.markdown(
        """
        <div class="panel panel-strong">
            <h3 style="margin-top: 0;">How to use this demo</h3>
            <p style="color: #547062;">Pick the hidden patient site, choose a search algorithm, and run the mission. The app will compare all algorithms, show which drone first detected the patient, and play two search replays from the drones' nadir cameras.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


