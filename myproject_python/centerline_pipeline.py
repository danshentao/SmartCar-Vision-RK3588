#!/usr/bin/env python3

from tracking_error_math import TrackingErrorCalculator


class CenterlineTracker:
    def __init__(
        self,
        prospect_line=None,
        startline=0,
        endline=0,
        initial_center_error=0.0,
    ):
        self._calculator = TrackingErrorCalculator(
            prospect_line=prospect_line,
            startline=startline,
            endline=endline,
            initial_center_error=initial_center_error,
        )

    def update(self, topology, centers, frame_width):
        self._calculator.frame_width = int(frame_width)
        return self._calculator.update(topology, fallback_center_pts=centers)

    def reset(self, center_error=0.0):
        self._calculator.reset(center_error)

