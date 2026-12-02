import sys
from pathlib import Path
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sort import Sort, associate_detections_to_trackers, iou


def test_iou_zero_area_safe():
    box_zero = np.array([10.0, 10.0, 10.0, 10.0])
    box_normal = np.array([0.0, 0.0, 20.0, 20.0])
    assert iou(box_zero, box_zero) == 0.0
    assert iou(box_zero, box_normal) == 0.0


def test_hungarian_assignment_strict_one_to_one():
    # Two overlapping detections competing for two nearby trackers:
    # Det 0 has high IoU with Trk 0 (0.85) and medium with Trk 1 (0.45).
    # Det 1 has highest IoU with Trk 0 (0.50) and slightly lower with Trk 1 (0.40).
    # Greedy per-detection argmax would assign BOTH Det 0 and Det 1 to Trk 0!
    # Optimal 1-to-1 Hungarian must assign Det 0 -> Trk 0 and Det 1 -> Trk 1.
    trackers = np.array([
        [0.0, 0.0, 100.0, 100.0, 0.0],
        [40.0, 0.0, 140.0, 100.0, 0.0],
    ])
    detections = np.array([
        [5.0, 0.0, 105.0, 100.0, 0.9],   # best match: Trk 0
        [20.0, 0.0, 120.0, 100.0, 0.9],  # closer to Trk 0 than Trk 1, but Trk 0 is taken
    ])

    matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
        detections, trackers, iou_threshold=0.2
    )

    assert len(matched) == 2
    assert len(set(matched[:, 0].tolist())) == 2
    assert len(set(matched[:, 1].tolist())) == 2
    assert len(unmatched_dets) == 0
    assert len(unmatched_trks) == 0


def test_sort_empty_detections_and_persistence():
    tracker = Sort(max_age=2, min_hits=1, iou_threshold=0.2)

    # Empty frame initially
    out_empty = tracker.update(np.empty((0, 5)))
    assert out_empty.shape == (0, 5)

    # Consistent single fish across 4 frames:
    # frame 0 creates tentative track, frames 1..3 emit confirmed track with same ID
    ids = []
    for step in range(4):
        x = 50.0 + step * 5.0
        dets = np.array([[x, 50.0, x + 60.0, 90.0, 0.9]])
        out = tracker.update(dets)
        if step >= 1:
            assert len(out) == 1
            ids.append(int(out[0, 4]))
    assert len(ids) == 3
    assert len(set(ids)) == 1

    # Missing for > max_age expires tracker
    for _ in range(4):
        out = tracker.update(np.empty((0, 5)))
        assert out.shape == (0, 5)
    assert len(tracker.trackers) == 0
