from __future__ import annotations

import argparse

import pandas as pd

from uav_vln_capstone.src.benchmark import run_navigation_episode
from uav_vln_capstone.src.scene import build_scene


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the lightweight UAV VLN benchmark.")
    parser.add_argument("--planner", choices=["rule-based", "openai-assisted"], default="rule-based")
    parser.add_argument("--difficulty", choices=["simple", "moderate", "complex"], default="moderate")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--demo-mode", action="store_true")
    parser.add_argument("--output", default="uav_vln_capstone/results.csv")
    args = parser.parse_args()

    rows = []
    for seed in range(1, args.episodes + 1):
        scene = build_scene(seed=seed, difficulty=args.difficulty)
        result = run_navigation_episode(scene=scene, planner_name=args.planner, demo_mode=args.demo_mode)
        rows.append(
            {
                "seed": seed,
                "difficulty": args.difficulty,
                "planner": args.planner,
                "instruction": result.instruction,
                "success": result.metrics.success,
                "path_efficiency": result.metrics.path_efficiency,
                "instruction_adherence": result.metrics.instruction_adherence,
                "collisions": result.metrics.collisions,
                "predicted_path_length": len(result.predicted_path),
                "optimal_path_length": len(result.optimal_path),
                "referenced_landmarks": ", ".join(result.referenced_landmarks),
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(args.output, index=False)

    print(frame.to_string(index=False))
    print()
    print("Saved benchmark results to:", args.output)
    print("Success rate:", round(frame["success"].mean(), 2))
    print("Mean path efficiency:", round(frame["path_efficiency"].mean(), 2))
    print("Mean instruction adherence:", round(frame["instruction_adherence"].mean(), 2))


if __name__ == "__main__":
    main()
