#!/usr/bin/env python3

import sys

from rknnlite.api import RKNNLite


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "ppyoloe_320_no_nms_rk3588_i8.rknn"
    rknn = RKNNLite()
    print("model", model)
    print("load", rknn.load_rknn(model))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))
    rknn.release()


if __name__ == "__main__":
    main()
