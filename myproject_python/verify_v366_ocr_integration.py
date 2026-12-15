import sys

import gold_lattice_avoid_debug_window_decoupled_npu_3fps_v366_ocr210_fixedparams as app


sys.argv = ["v366"]
args = app.parse_args()
server = app.BoardOcrAutoServer(args)
try:
    print(f"OCR_ROOT={server.rknn_dir}")
    print(f"OCR_DET={server.rknn_dir / 'models' / 'det.rknn'}")
    print(f"OCR_REC={server.rknn_dir / 'models' / 'rec.rknn'}")
    print(f"OCR_CLS={server.rknn_dir / 'models' / 'cls.rknn'}")
    engine = server._ensure_rknn_ocr()
    print(f"OCR_ENGINE={type(engine).__name__}")
    print(f"OCR_CORE={server._ocr_core}")
    print("V366_OCR_INTEGRATION_OK")
finally:
    server.stop()
