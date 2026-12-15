#!/usr/bin/env python3

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from mst_path_math import analyze_track_topology
except ImportError:
    analyze_track_topology = None


Point = Tuple[int, int]
Topology = Dict[str, object]


def _point(point: Sequence[float]) -> Point:
    return (int(point[0]), int(point[1]))


def _points(points: Optional[Iterable[Sequence[float]]]) -> List[Point]:
    if not points:
        return []
    return [_point(point) for point in points]


def calculate_tracking_error(
    topology: Optional[Topology],
    fallback_center_pts: Optional[Iterable[Sequence[float]]] = None,
    frame_width: int = 640,
    prospect_line: Optional[int] = None,
    startline: int = 0,
    endline: int = 0,
    last_center_error: float = 0.0,
) -> Dict[str, object]:
    topology = topology or {}
    guide_points = _points(topology.get("selected_path"))
    if not guide_points:
        guide_points = _points(fallback_center_pts)

    frame_center_x = frame_width / 2.0 if frame_width > 0 else 0.0
    result = {
        "center_error": float(last_center_error),
        "prospect_x": 0.0,
        "has_valid_path": False,
        "guide_points": [],
        "frame_center_x": frame_center_x,
        "prospect_line": 0 if prospect_line is None else int(prospect_line),
        "startline": int(startline),
        "endline": int(endline),
        "startline_point": None,
        "endline_point": None,
        "selected_range_points": [],
    }

    if not guide_points or frame_width <= 0:
        return result

    guide_points = sorted(guide_points, key=lambda point: (-point[1], point[0]))
    result["guide_points"] = guide_points

    n = len(guide_points)
    start_idx = max(0, min(int(startline), n - 1))
    end_top_idx = max(0, min(int(endline), n - 1))
    end_idx = (n - 1) - end_top_idx
    if start_idx > end_idx:
        start_idx, end_idx = end_idx, start_idx

    selected_range_points = guide_points[start_idx : end_idx + 1]
    prospect_x = sum(float(point[0]) for point in selected_range_points) / float(
        len(selected_range_points)
    )

    result["startline"] = start_idx
    result["endline"] = end_top_idx
    result["startline_point"] = guide_points[start_idx]
    result["endline_point"] = guide_points[end_idx]
    result["selected_range_points"] = selected_range_points

    result["prospect_x"] = prospect_x
    result["center_error"] = prospect_x - frame_center_x
    result["has_valid_path"] = True
    return result


class TrackingErrorCalculator:
    def __init__(
        self,
        frame_width: int = 640,
        prospect_line: Optional[int] = None,
        startline: int = 0,
        endline: int = 0,
        initial_center_error: float = 0.0,
    ):
        self.frame_width = int(frame_width)
        self.prospect_line = prospect_line
        self.startline = int(startline)
        self.endline = int(endline)
        self.last_center_error = float(initial_center_error)

    def reset(self, center_error: float = 0.0):
        self.last_center_error = float(center_error)

    def update(
        self,
        topology: Optional[Topology],
        fallback_center_pts: Optional[Iterable[Sequence[float]]] = None,
    ):
        result = calculate_tracking_error(
            topology,
            fallback_center_pts=fallback_center_pts,
            frame_width=self.frame_width,
            prospect_line=self.prospect_line,
            startline=self.startline,
            endline=self.endline,
            last_center_error=self.last_center_error,
        )
        if result["has_valid_path"]:
            self.last_center_error = float(result["center_error"])
        return result


def calculate_from_centers(
    centers: Iterable[Sequence[float]],
    frame_width: int = 640,
    frame_height: int = 480,
    prospect_line: Optional[int] = None,
    startline: int = 0,
    endline: int = 0,
    preferred_branch_idx: int = -1,
    enable_debug: bool = False,
):
    if analyze_track_topology is None:
        raise RuntimeError("mst_path_math.py is required for calculate_from_centers()")

    centers = _points(centers)
    topology = analyze_track_topology(
        centers,
        frame_width=frame_width,
        frame_height=frame_height,
        enable_debug=enable_debug,
        preferred_branch_idx=preferred_branch_idx,
    )
    tracking = calculate_tracking_error(
        topology,
        fallback_center_pts=centers,
        frame_width=frame_width,
        prospect_line=prospect_line,
        startline=startline,
        endline=endline,
    )
    return {"topology": topology, "tracking": tracking}

