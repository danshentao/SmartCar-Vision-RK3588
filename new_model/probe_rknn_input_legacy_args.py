#!/usr/bin/env python3

import numpy as np
from rknnlite.api import RKNNLite


def call(rknn, name, arr, **kwargs):
    try:
        outputs = rknn.inference(inputs=[arr], **kwargs)
        print(name, "OK" if outputs is not None else "NONE", [getattr(o, "shape", None) for o in (outputs or [])])
    except Exception as exc:
        print(name, "ERR", repr(exc))


def main():
    rknn = RKNNLite()
    print("load", rknn.load_rknn("ppyoloe_320_no_nms_rk3588_i8.rknn"))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))
    nhwc = np.zeros((1, 320, 320, 3), dtype=np.uint8)
    nchw = np.zeros((1, 3, 320, 320), dtype=np.uint8)
    for arr_name, arr in [("nhwc", nhwc), ("nchw", nchw)]:
        call(rknn, arr_name + "_format_str_nhwc", arr, data_format="nhwc")
        call(rknn, arr_name + "_format_str_nchw", arr, data_format="nchw")
        call(rknn, arr_name + "_dtype_uint8", arr, data_type="uint8")
        call(rknn, arr_name + "_dtype_float32", arr.astype(np.float32), data_type="float32")
        call(rknn, arr_name + "_pass_scalar0", arr, inputs_pass_through=0)
        call(rknn, arr_name + "_pass_scalar1", arr, inputs_pass_through=1)
        call(rknn, arr_name + "_format_dtype", arr, data_format="nchw", data_type="uint8")
    rknn.release()


if __name__ == "__main__":
    main()
