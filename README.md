# Drone Vision-Language Navigation: Cooperative Rescue Search

A capstone project that simulates **two-drone cooperative rescue search** on a campus environment. Two rescue drones launch from opposite bases, use **nadir camera views** to search for a hidden target, optionally use **language hints** such as `near Maxcy Hall` or `south side of campus`, and hand off final response to the best-positioned drone after detection.

## Demo Media

### App Overview

![App overview demo](assets/media/app-overview.gif)

### Search Comparison

![Search comparison demo](assets/media/search-comparison.gif)

## Project Overview

This project reframes drone vision-language navigation as a **cooperative search-and-response** problem:

- two drones start from opposite rescue bases
- the rescue target location is hidden at mission start
- drones search using local camera footprints rather than a global target label
- language clues act as a **search prior**, not as direct target coordinates
- once a target is detected, the system selects the best responder

## Key Features

- **Campus search environment** with buildings, obstacle cues, and a hard no-fly zone
- **Two-drone swarm search** from west and east rescue bases
- **Three search algorithms**:
  - Sector Sweep
  - Spiral Search
  - Risk-Aware Search
- **Language-guided search bias** for hints such as:
  - `near Maxcy Hall`
  - `south side of campus`
  - `east of Bartels Hall`
- **Visual detection logic** based on drone camera footprint coverage
- **Responder handoff** after detection
- **Operator replay** and **drone search videos**

## Demo Screenshots

### App Overview

![App overview](assets/images/app-overview.jpg)

### Campus Search Map

![Campus map](assets/images/campus-map.jpg)

### Search Algorithm Comparison

![Search algorithms](assets/images/search-algorithms.png)

### Language Guidance Outcome

![Language-guided results](assets/images/language-guidance-results.png)

## Method Summary

1. Build a campus map with landmarks, rescue bases, obstacles, and restricted airspace.
2. Launch two drones from opposite sides of the campus.
3. Parse an optional language clue into a search bias.
4. Execute a cooperative search strategy.
5. Detect the target when it enters a local nadir camera footprint.
6. Choose the best-positioned drone for the final response handoff.

## Repository Structure

```text
uav_vln_capstone/
|- app.py
|- run_benchmark.py
|- test_results.csv
|- assets/
|  |- images/
|  `- media/
`- src/
   |- __init__.py
   |- altitude.py
   |- benchmark.py
   |- camera.py
   |- delivery.py
   |- heights.py
   |- navigation.py
   |- planner.py
   |- rendering.py
   |- scene.py
   |- schemas.py
   |- swarm.py
   `- visual_styles.py
```

## Main Files

- `app.py`
  - Streamlit interface and demo workflow
- `src/scene.py`
  - campus layout, landmarks, rescue bases, and map scaling
- `src/rendering.py`
  - operator map and swarm replay rendering
- `src/camera.py`
  - nadir camera model and footprint generation
- `src/swarm.py`
  - cooperative search logic, language-hint biasing, detection, and handoff
- `src/navigation.py`
  - pathfinding and energy-aware routing

## Run Locally

From the workspace root:

```powershell
streamlit run app.py
```

Or with the local virtual environment:

```powershell
python -m streamlit run app.py
```

## Python Requirements

Install the project dependencies:

```powershell
pip install -r requirements.txt
```

## Results Interpretation

One of the interesting findings in this project is that **language guidance can reduce the difference between search algorithms**.

- Without a clue, each algorithm explores the campus differently and detection times vary more.
- With a strong clue, all algorithms are biased toward the same likely region.
- As a result, their performances converge because the search space becomes smaller.

## Future Work

- add richer visual target appearance and stronger camera realism
- support more advanced natural-language spatial descriptions
- compare against BFS-style or learned search policies
- extend from two drones to larger cooperative swarms
- add moving targets or dynamic emergency scenarios

