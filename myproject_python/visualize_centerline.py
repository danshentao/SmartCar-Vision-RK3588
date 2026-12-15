#!/usr/bin/env python3

import cv2


def draw_centerline_overlay(
    frame,
    binary_result,
    topology,
    tracking,
    show_centers=True,
    show_mst=True,
    show_centerline=True,
    show_text=True,
):
    overlay = frame.copy()
    all_points = binary_result.get("mst_centers") or binary_result.get("centers", [])
    frame_height, frame_width = overlay.shape[:2]

    color_green = (0, 255, 0)
    color_blue = (255, 0, 0)
    color_point = (0, 0, 255)
    color_start = (0, 255, 255)
    color_fork = (255, 255, 255)
    color_startline = (0, 0, 255)
    color_endline = (0, 255, 255)

    if show_mst:
        arrow_start_pt = tuple(int(v) for v in topology.get("arrow_start_pt", (320, 480)))
        if all_points:
            bottom_point = max(all_points, key=lambda point: point[1])
            cv2.line(
                overlay,
                arrow_start_pt,
                tuple(int(v) for v in bottom_point),
                color_green,
                2,
            )

        for edge in topology.get("selected_edges", []):
            start = tuple(int(v) for v in all_points[edge[0]])
            end = tuple(int(v) for v in all_points[edge[1]])
            cv2.line(overlay, start, end, color_green, 2)

        for edge in topology.get("alternative_edges", []):
            start = tuple(int(v) for v in all_points[edge[0]])
            end = tuple(int(v) for v in all_points[edge[1]])
            cv2.line(overlay, start, end, color_blue, 2)

        if show_centers:
            fork_point = tuple(int(v) for v in topology.get("fork_point", (0, 0)))
            has_fork_point = bool(topology.get("has_fork_point"))
            for point in all_points:
                point_xy = tuple(int(v) for v in point)
                if has_fork_point and point_xy == fork_point:
                    cv2.circle(overlay, point_xy, 8, color_fork, -1)
                else:
                    cv2.circle(overlay, point_xy, 5, color_point, -1)
            cv2.circle(overlay, arrow_start_pt, 8, color_start, -1)

    if show_centerline and tracking.get("has_valid_path"):
        startline_point = tracking.get("startline_point")
        endline_point = tracking.get("endline_point")
        if startline_point is not None:
            start_y = int(startline_point[1])
            cv2.line(
                overlay,
                (0, start_y),
                (frame_width - 1, start_y),
                color_startline,
                1,
            )
        if endline_point is not None:
            end_y = int(endline_point[1])
            cv2.line(
                overlay,
                (0, end_y),
                (frame_width - 1, end_y),
                color_endline,
                1,
            )

    if show_text:
        cv2.putText(
            overlay,
            f"arrows: {binary_result.get('arrow_count', 0)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            overlay,
            f"center_error: {tracking.get('center_error', 0.0):.1f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            overlay,
            f"prospect_x: {tracking.get('prospect_x', 0.0):.1f}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            overlay,
            f"startline: {tracking.get('startline', 0)} endline: {tracking.get('endline', 0)}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    return overlay

