#!/bin/bash
cd /home/orangepi/Desktop/417work/myproject_python || exit 1

export OPENCV_OPENCL_RUNTIME=disabled
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

stdbuf -oL -eL python3 -X faulthandler gold_lattice_avoid_debug_window.py \
  --web-preview \
  --no-window \
  --web-port 8091 \
  --web-quality 30 \
  --gold-enabled 0 \
  --board-ocr-enabled 0 \
  --traffic-stop-enabled 0 \
  --avoidance-enabled 1 \
  --avoidance-planner lattice \
  --lattice-enabled 1 \
  --lattice-debug 1 \
  --lattice-stop-enabled 0 \
  --lattice-offsets=-200,-160,-120,-80,-40,0,40,80,120 \
  --lattice-w-right-bias 1.0 \
  --lattice-w-edge 18.0 \
  --lattice-w-switch 7.0 \
  --lattice-switch-penalty 8.0 \
  --lattice-human-base-expand 82 \
  --lattice-human-uncertainty 15 \
  --lattice-w-obs 11.5 \
  --lattice-target-slew-px 86 \
  --lattice-hold-frames 10 \
  --lattice-safe-frames 7 \
  --lattice-lookahead-ratio 0.61 \
  --lattice-follow-index 9 \
  --detector-worker-enabled 1 \
  --detector-worker-type thread \
  --detector-rknn-core 0 \
  --ocr-worker-enabled 0 \
  --detector-max-age-ms 180 \
  --planner-hz-limit 40 \
  --display-stride 1 \
  --web-update-stride 2 \
  --verbose 1 \
  --tc264-print-every 1
