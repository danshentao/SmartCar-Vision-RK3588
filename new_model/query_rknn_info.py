#!/usr/bin/env python3

import inspect

from rknnlite.api import RKNNLite


def main():
    model = "ppyoloe_320_no_nms_rk3588_i8.rknn"
    rknn = RKNNLite()
    print("load", rknn.load_rknn(model))
    print("init", rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0))
    print("inference_signature", inspect.signature(rknn.inference))
    print("has_query", hasattr(rknn, "query"))
    print("rknn_methods", [name for name in dir(rknn) if "query" in name.lower()])
    print("lite_constants", [name for name in dir(RKNNLite) if "QUERY" in name or "INPUT" in name or "OUTPUT" in name])
    if hasattr(rknn, "query"):
        for name in dir(RKNNLite):
            if "QUERY" in name or "INPUT" in name or "OUTPUT" in name:
                value = getattr(RKNNLite, name)
                try:
                    print("query", name, rknn.query(value))
                except Exception as exc:
                    print("query_error", name, repr(exc))
    rknn.release()


if __name__ == "__main__":
    main()
