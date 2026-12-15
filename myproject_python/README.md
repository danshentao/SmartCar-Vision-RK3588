# myproject_python pure math tracking

This folder contains pure Python math versions of the path logic.

No OpenCV and no numpy are needed for the tracking-error part.

## Files

- `mst_path_math.py`: pure-math MST path analyzer.
- `tracking_error_math.py`: pure-math MST selected path to `center_error` calculator.
- `tests/test_tracking_error_math.py`: direct tests for the tracking-error calculator.

## Run Tests

```bash
cd /home/orangepi/Desktop/417work/myproject_python
python3 tests/test_tracking_error_math.py
```

## Calculate From Centers

```bash
cd /home/orangepi/Desktop/417work/myproject_python
python3 tracking_error_math.py --centers '[[320,460],[330,410],[340,360],[360,310],[380,260],[400,210]]'
```

Output contains:

- `topology.selected_path`: MST selected path.
- `tracking.prospect_x`: front-looking x position.
- `tracking.center_error`: `prospect_x - frame_width / 2`.
- `tracking.has_valid_path`: whether current data was enough to compute a fresh error.

## Use In Python

```python
from mst_path_math import analyze_track_topology
from tracking_error_math import TrackingErrorCalculator

centers = [(320, 460), (330, 410), (340, 360)]
topology = analyze_track_topology(centers, frame_width=640, frame_height=480)

calculator = TrackingErrorCalculator(frame_width=640, prospect_line=5)
result = calculator.update(topology, fallback_center_pts=centers)

print(result["center_error"])
```