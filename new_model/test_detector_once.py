#!/usr/bin/env python3

import numpy as np

from new_model_shm_detector import RKNNDetector, load_labels


def main():
    detector = RKNNDetector(
        "ppyoloe_320_raw_head_deploy_rk3588_i8_toolkit2_2.1.0.rknn",
        load_labels("coco.names"),
        threshold=0.55,
        core=0,
        img_size=320,
    )
    try:
        detections = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        print("DETECT_OK", len(detections), detections[:3])
    finally:
        detector.release()


if __name__ == "__main__":
    main()
