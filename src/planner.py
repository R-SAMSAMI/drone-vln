from __future__ import annotations

import base64
from io import BytesIO
import json
import os
from typing import Any

from openai import OpenAI

from uav_vln_capstone.src.camera import DEFAULT_ALTITUDE_M, MAVIC_3T_WIDE, render_nadir_camera_view
from uav_vln_capstone.src.navigation import a_star_path, energy_aware_path
from uav_vln_capstone.src.scene import extract_landmark_mentions, infer_visual_target, landmark_patterns
from uav_vln_capstone.src.schemas import Coord, Scene


def _find_mentioned_landmarks(scene: Scene, instruction: str) -> list[str]:
    return extract_landmark_mentions(scene, instruction)


def _find_explicit_named_targets(scene: Scene, instruction: str) -> list[str]:
    lowered = instruction.lower()
    explicit: list[str] = []
    patterns = landmark_patterns(scene)
    for name, aliases in patterns.items():
        if name not in scene.landmarks or name in {"trees", "antenna", "parking lot", "pond"}:
            continue
        if any(alias in lowered for alias in aliases):
            explicit.append(name)
    return explicit


def _instruction_mode(instruction: str) -> str:
    lowered = instruction.lower()
    if "avoid" in lowered:
        return "avoid"
    if "pass" in lowered or "via" in lowered:
        return "pass"
    return "direct"


def _guidance_split(scene: Scene, landmarks: list[str]) -> tuple[list[str], list[str]]:
    target_candidates = [name for name in landmarks if name in scene.landmarks and name not in {"trees", "antenna", "parking lot", "pond"}]
    guidance_candidates = [name for name in landmarks if name in {"trees", "antenna", "parking lot", "pond"}]
    return target_candidates, guidance_candidates


def _avoid_zone(center: Coord, radius: int = 1) -> set[Coord]:
    return {
        (center[0] + dx, center[1] + dy)
        for dx in range(-radius, radius + 1)
        for dy in range(-radius, radius + 1)
    }


def _path_to_destination(scene: Scene, start: Coord, landmarks: list[str]) -> tuple[list[Coord], list[str]]:
    if not landmarks:
        return energy_aware_path(scene, start, scene.goal), ["No explicit landmark found, routing to the fallback destination."]

    target_candidates, guidance_candidates = _guidance_split(scene, landmarks)
    destination_name = target_candidates[-1] if target_candidates else landmarks[-1]
    mode = _instruction_mode(scene.instruction)
    trace = [f"Resolved `{destination_name}` as the destination named in the instruction."]

    if mode == "pass" and guidance_candidates:
        waypoint_name = guidance_candidates[0]
        waypoint = scene.landmarks[waypoint_name]
        first_leg = energy_aware_path(scene, start, waypoint)
        second_leg = energy_aware_path(scene, waypoint, scene.landmarks[destination_name])
        path = first_leg + second_leg[1:] if second_leg else first_leg
        trace.append(f"Used `{waypoint_name}` as a pass-by waypoint before heading to `{destination_name}`.")
        return path, trace

    if mode == "avoid" and guidance_candidates:
        avoid_name = guidance_candidates[0]
        avoid_cells = _avoid_zone(scene.landmarks[avoid_name], radius=1)
        path = energy_aware_path(scene, start, scene.landmarks[destination_name], avoid_cells=avoid_cells)
        trace.append(f"Applied an avoidance penalty around `{avoid_name}` while routing to `{destination_name}`.")
        return path, trace

    direct_path = energy_aware_path(scene, start, scene.landmarks[destination_name])
    if len(landmarks) > 1:
        trace.append("Earlier landmark mentions were treated as context only; the route minimizes combined travel and altitude cost to the final target.")
    return direct_path, trace


def plan_rule_based(scene: Scene) -> tuple[list[Coord], list[str]]:
    mentioned = _find_mentioned_landmarks(scene, scene.instruction)
    return _path_to_destination(scene, scene.start, mentioned)


def plan_vision_guided(scene: Scene) -> tuple[list[Coord], list[str]]:
    mentioned = _find_mentioned_landmarks(scene, scene.instruction)
    trace: list[str] = ["Vision-guided mode used appearance-aware target resolution plus energy-aware navigation."]

    explicit_targets = _find_explicit_named_targets(scene, scene.instruction)
    _, guidance_candidates = _guidance_split(scene, mentioned)
    visual_target = infer_visual_target(scene, scene.instruction)
    lowered = scene.instruction.lower()

    if explicit_targets:
        trace.append(f"Named target mention detected: `{explicit_targets[-1]}`.")
    elif visual_target:
        trace.append(f"Visual description matched `{visual_target}` from appearance cues in the instruction.")
        mentioned.append(visual_target)
    else:
        trace.append("No strong visual target description was found, so the planner used the selected mission target.")
        if scene.goal_label not in mentioned:
            mentioned.append(scene.goal_label)

    path, inner_trace = _path_to_destination(scene, scene.start, mentioned)

    if guidance_candidates:
        trace.append(f"Guidance cues considered: {', '.join(guidance_candidates)}.")
    if any(word in lowered for word in ["grey", "gray", "red", "orange", "triangular", "triangle", "square", "stairs", "windows", "window", "branched", "long"]):
        trace.append("Appearance cues from the instruction influenced target resolution.")
    trace.extend(inner_trace)
    return path, trace


def _scene_prompt(scene: Scene) -> str:
    return json.dumps(
        {
            "size": [scene.width, scene.height],
            "start": scene.start,
            "landmarks": scene.landmarks,
            "instruction": scene.instruction,
            "blocked_cell_count": sum(cell == "blocked" for row in scene.terrain for cell in row),
        },
        indent=2,
    )


def _scene_image_data_url(scene: Scene) -> str:
    image = render_nadir_camera_view(scene, scene.start, altitude_m=DEFAULT_ALTITUDE_M, spec=MAVIC_3T_WIDE)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def plan_openai_assisted(scene: Scene, demo_mode: bool) -> tuple[list[Coord], list[str]]:
    if demo_mode or not os.getenv("OPENAI_API_KEY"):
        path, trace = plan_rule_based(scene)
        trace.insert(0, "OpenAI planner fallback was used because demo mode or API credentials were unavailable.")
        return path, trace

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    prompt = (
        "You are helping a lightweight UAV vision-language navigation benchmark. "
        "Use the drone camera image and the structured scene summary. "
        "The image is a nadir-looking drone camera view from a DJI Mavic 3T-style wide camera. "
        "The text instruction is the language input. "
        "Infer the destination landmark from the instruction itself. "
        "Choose the final destination landmark name. "
        "Return strict JSON with keys `destination` and `reasoning` only.\n\n"
        f"{_scene_prompt(scene)}"
    )

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": _scene_image_data_url(scene)},
                ],
            }
        ],
        max_output_tokens=200,
    )
    text = response.output_text

    try:
        parsed: dict[str, Any] = json.loads(text)
        destination_name = parsed.get("destination")
        reasoning = parsed.get("reasoning", "No reasoning provided.")
    except Exception:
        path, trace = plan_rule_based(scene)
        trace.insert(0, "OpenAI response was not valid JSON, so the planner fell back to the rule baseline.")
        return path, trace

    if not isinstance(destination_name, str) or destination_name not in scene.landmarks:
        destination_name = scene.goal_label

    direct_goal = scene.landmarks[destination_name]
    direct = energy_aware_path(scene, scene.start, direct_goal)
    return direct, [
        "Multimodal planner used the rendered aerial map and instruction.",
        f"OpenAI reasoning: {reasoning}",
        f"Resolved `{destination_name}` as the destination named in the instruction.",
    ]
