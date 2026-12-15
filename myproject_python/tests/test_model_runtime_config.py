#!/usr/bin/env python3

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import model_runtime_config as config


def test_model_runtime_paths_point_to_data4_21_project():
    assert str(config.REFERENCE_SETUPUI_DIR).endswith(
        "/1.4/experiments/exp_data4_21_rknn/setupUI"
    )
    assert str(config.REFERENCE_INFER_BASE_DIR).endswith(
        "/1.4/experiments/exp_data4_21_rknn/setupUI/infer_wrap/base"
    )


def test_threshold_is_clamped():
    assert config.clamp_threshold(-1.0) == 0.0
    assert config.clamp_threshold(0.5) == 0.5
    assert config.clamp_threshold(2.0) == 1.0


def test_runtime_model_info_matches_reference_model():
    info = config.runtime_model_info(threshold=0.5)

    assert info["setupui_dir"].endswith("exp_data4_21_rknn/setupUI")
    assert len(info["models"]) == 1
    assert info["models"][0].endswith("rknn_opt_data4_21_meanstd_i8.rknn")
    assert info["names_file"].endswith("coco.names")
    assert info["labels"] == ("car", "gold", "human", "board")
    assert info["threshold"] == 0.5


if __name__ == "__main__":
    test_model_runtime_paths_point_to_data4_21_project()
    test_threshold_is_clamped()
    test_runtime_model_info_matches_reference_model()
    print("model runtime config tests passed")

