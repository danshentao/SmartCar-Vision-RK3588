import json
import sys

import gold_lattice_avoid_debug_window_decoupled_npu_3fps_v366_ocr210_fixedparams as app


sys.argv = ["v366"]
args = app.parse_args()
print(
    json.dumps(
        {
            "ocr_dir": str(args.board_ocr_rknn_dir),
            "ocr_core": args.board_ocr_rknn_core,
            "ocr_stride": args.board_ocr_stride,
            "left_bias": args.target_x_quadratic_offset_bias,
            "lookahead_y": args.line_lookahead_y,
            "right_warn_x": args.line_warning_right_prospect_x,
            "right_emergency_x": args.line_emergency_right_prospect_x,
            "right_warn_target": args.line_warning_right_target_x,
            "right_emergency_target": args.line_emergency_right_target_x,
            "lost_force_target": args.line_lost_force_target_x,
            "reconnect": args.tc264_reconnect_enabled,
            "reconnect_interval": args.tc264_reconnect_interval,
        },
        ensure_ascii=False,
        indent=2,
    )
)
