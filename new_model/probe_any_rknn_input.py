#!/usr/bin/env python3

import sys

import numpy as np
from rknnlite.api import RKNNLite


def try_case(rknn, name, arr, **kwargs):
    try:
        outputs = rknn.inference(inputs=[arr], **kwargs)
        if outputs is None:
            print(name, "FAIL outputs=None")
            return
        print(
            name,
            "OK",
            "shapes=",
            [getattr(item, "shape", None) for item in outputs],
            "dtypes=",
            [getattr(item, "dtype", None) for item in outputs],
        )
    except Exception as exc:
        print(name, "ERR", repr(exc))


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "ppyoloe_320_no_nms_rk3588_i8.rknn"
    rknn = RKNNLite()
    print("model", model)
    print("load", rknn.load_rknn(model))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))
    nhwc = np.zeros((1, 320, 320, 3), dtype=np.uint8)
    nchw = np.zeros((1, 3, 320, 320), dtype=np.uint8)
    try_case(rknn, "nhwc_u8_default", nhwc)
    try_case(rknn, "nchw_u8_default", nchw)
    try_case(rknn, "nhwc_u8_nhwc", nhwc, data_format=["nhwc"])
    try_case(rknn, "nchw_u8_nchw", nchw, data_format=["nchw"])
    rknn.release()


if __name__ == "__main__":
    main()
