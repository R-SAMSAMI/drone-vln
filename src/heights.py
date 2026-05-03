from __future__ import annotations


LANDMARK_HEIGHTS_M = {
    "beckerman recreation center": 14.0,
    "kaplan hall": 11.0,
    "bartels hall": 14.0,
    "buckman hall": 13.0,
    "dodds hall": 16.0,
    "bergami center": 24.0,
    "maxcy hall": 18.0,
    "peterson library": 15.0,
    "bsac": 10.0,
    "bixler hall": 12.0,
    "celentano hall": 18.0,
    "zolad stadium": 6.0,
    "trees": 8.0,
    "trees north": 8.0,
    "trees central": 8.0,
    "tree cluster east": 10.0,
    "tree cluster south": 9.0,
    "antenna": 22.0,
    "antenna central": 24.0,
    "antenna south": 20.0,
    "parking lot": 3.0,
}


def landmark_height_m(name: str) -> float:
    return LANDMARK_HEIGHTS_M.get(name, 8.0)
