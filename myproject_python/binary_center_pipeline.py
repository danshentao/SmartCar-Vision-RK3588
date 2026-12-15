#!/usr/bin/env python3

import cv2
import numpy as np

from blue_arrow_binary import process_arrow_image, white_area


def _polygon_mask(shape, polygons):
    mask = np.zeros(shape, dtype=np.uint8)
    for polygon in polygons or []:
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)
    return mask


def _extract_filtered(frame, forbidden_polygons, forbidden_area_threshold, binary_params=None):
    mask, _arrow_count, _total_area, _white_pixel_count, _centers = process_arrow_image(
        frame,
        params=binary_params,
    )
    forbidden_mask = _polygon_mask(mask.shape, forbidden_polygons)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    filtered_mask = np.zeros_like(mask)
    centers = []
    removed_centers = []
    arrow_count = 0
    total_area = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area <= white_area:
            continue

        contour_mask = np.zeros_like(mask)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        intersects_forbidden = bool(np.any((contour_mask > 0) & (forbidden_mask > 0)))

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        center = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))

        if intersects_forbidden and area < forbidden_area_threshold:
            removed_centers.append(center)
            continue

        cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        arrow_count += 1
        total_area += area
        centers.append(center)

    white_pixel_count = np.sum(filtered_mask > 0)
    return filtered_mask, arrow_count, total_area, white_pixel_count, centers, removed_centers


def extract_binary_centers(
    frame,
    forbidden_polygons=None,
    forbidden_area_threshold=200,
    extra_centers=None,
    binary_params=None,
):
    if forbidden_polygons:
        (
            mask,
            arrow_count,
            total_area,
            white_pixel_count,
            centers,
            removed_centers,
        ) = _extract_filtered(
            frame,
            forbidden_polygons,
            forbidden_area_threshold,
            binary_params=binary_params,
        )
    else:
        mask, arrow_count, total_area, white_pixel_count, centers = process_arrow_image(
            frame,
            params=binary_params,
        )
        removed_centers = []

    extra_centers = [tuple(point) for point in (extra_centers or [])]
    mst_centers = list(centers) + extra_centers
    return {
        "mask": mask,
        "arrow_count": arrow_count,
        "total_area": total_area,
        "white_pixel_count": int(white_pixel_count),
        "centers": centers,
        "extra_centers": extra_centers,
        "mst_centers": mst_centers,
        "removed_centers": removed_centers,
    }

