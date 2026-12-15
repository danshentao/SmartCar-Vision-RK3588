#!/usr/bin/env python3
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite


def main():
    model = Path("ppyoloe_320_raw_head_deploy_rk3588_i8_toolkit2_2.1.0.rknn")
    rknn = RKNNLite()
    print("model", model)
    print("load", rknn.load_rknn(str(model)))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))
    x = np.zeros((1, 320, 320, 3), dtype=np.uint8)
    outputs = rknn.inference(inputs=[x])
    print("num_outputs", len(outputs))
    for i, output in enumerate(outputs):
        arr = np.asarray(output)
        print(
            i,
            "shape",
            arr.shape,
            "dtype",
            arr.dtype,
            "min",
            float(np.nanmin(arr)),
            "max",
            float(np.nanmax(arr)),
        )
    rknn.release()


if __name__ == "__main__":
    main()
