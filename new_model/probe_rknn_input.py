#!/usr/bin/env python3

import numpy as np
from rknnlite.api import RKNNLite


def try_case(rknn, name, arr, data_format=None, inputs_pass_through=None):
    try:
        kwargs = {}
        if data_format is not None:
            kwargs["data_format"] = data_format
        if inputs_pass_through is not None:
            kwargs["inputs_pass_through"] = inputs_pass_through
        outputs = rknn.inference(inputs=[arr], **kwargs)
        if outputs is None:
            print(name, "FAIL outputs=None")
            return
        shapes = [getattr(item, "shape", None) for item in outputs]
        dtypes = [getattr(item, "dtype", None) for item in outputs]
        print(name, "OK", "shapes=", shapes, "dtypes=", dtypes)
    except Exception as exc:
        print(name, "ERR", repr(exc))


def main():
    rknn = RKNNLite()
    print("load", rknn.load_rknn("ppyoloe_320_no_nms_rk3588_i8.rknn"))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))

    nhwc_u8 = np.zeros((1, 320, 320, 3), dtype=np.uint8)
    nchw_u8 = np.zeros((1, 3, 320, 320), dtype=np.uint8)
    nhwc_f32 = nhwc_u8.astype(np.float32)
    nchw_f32 = nchw_u8.astype(np.float32)

    cases = [
        ("nhwc_u8_default", nhwc_u8, None, None),
        ("nhwc_u8_nhwc", nhwc_u8, ["nhwc"], None),
        ("nhwc_u8_nchw", nhwc_u8, ["nchw"], None),
        ("nchw_u8_default", nchw_u8, None, None),
        ("nchw_u8_nchw", nchw_u8, ["nchw"], None),
        ("nchw_u8_nhwc", nchw_u8, ["nhwc"], None),
        ("nhwc_f32_default", nhwc_f32, None, None),
        ("nchw_f32_default", nchw_f32, None, None),
        ("nhwc_u8_pass0", nhwc_u8, None, [0]),
        ("nhwc_u8_pass1", nhwc_u8, None, [1]),
        ("nchw_u8_pass0", nchw_u8, None, [0]),
        ("nchw_u8_pass1", nchw_u8, None, [1]),
    ]
    for case in cases:
        try_case(rknn, *case)
    rknn.release()


if __name__ == "__main__":
    main()
