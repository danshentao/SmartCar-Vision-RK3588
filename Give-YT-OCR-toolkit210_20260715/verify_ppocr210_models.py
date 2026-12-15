#!/usr/bin/env python3
from pathlib import Path

from ppocr3_rknn_shm_ocr import RknnModel


def main():
    model_dir = Path(__file__).resolve().parent / "models"
    for name in ("det", "rec", "cls"):
        path = model_dir / f"{name}.rknn"
        print(f"=== LOAD_{name.upper()} ===", flush=True)
        model = RknnModel(path, core_id=2)
        try:
            print(f"[VERIFY_OK] {path}", flush=True)
        finally:
            model.release()


if __name__ == "__main__":
    main()
