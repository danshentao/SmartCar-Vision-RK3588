#!/usr/bin/env python3

from mst_path_math import analyze_track_topology


def build_mst_topology(
    centers,
    frame_width,
    frame_height,
    preferred_branch_idx=-1,
    main_path="normal",
    enable_debug=False,
):
    return analyze_track_topology(
        centers,
        frame_width=frame_width,
        frame_height=frame_height,
        enable_debug=enable_debug,
        preferred_branch_idx=preferred_branch_idx,
        main_path=main_path,
    )

