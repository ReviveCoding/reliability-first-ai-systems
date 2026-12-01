import numpy as np

from .localization import Detections, matched_counts, nms
from .verify import verify


def test_frozen_study_summaries():
    assert verify()["status"] == "PASS"


def test_each_class_preserves_its_detector_score():
    boxes = np.array([[0, 0, 1, 1], [0, 0, .5, .5]])
    proposals = Detections(boxes, np.array([[.5, .3, .6], [.8, .1, .2]]))
    shortlist = proposals.labelled("per_class").shortlist(.25, 1)
    assert shortlist.classes.tolist() == [0, 2, 1]
    np.testing.assert_array_equal(shortlist.confidence, [.8, .6, .3])
    assert nms(shortlist.boxes, shortlist, .5, 30).tolist() == [0, 1, 2]


def test_duplicate_and_wrong_class_leave_genuine_misses():
    truth = np.array([[0, 0, .5, .5], [.6, .6, 1, 1]])
    detections = truth[[0, 0, 1]]
    hits, misses = matched_counts(detections, np.array([0, 0, 0]), truth, np.array([0, 1]))
    assert hits.tolist() == [1, 0, 0]
    assert misses.tolist() == [0, 1, 0]
    hits, misses = matched_counts(detections[:0], np.array([], int), truth, np.array([0, 1]))
    assert hits.sum() == 0 and misses.tolist() == [1, 1, 0]
