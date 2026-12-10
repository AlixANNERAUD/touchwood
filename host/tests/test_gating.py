"""One-to-one matching and error counts of the gates."""

import numpy as np

from touchwood.gating import event_gate, gate_errors, match_one_to_one, merge_events


def test_each_reference_matches_at_most_one_detection():
    # Two detections are near the same reference: only the nearer one matches.
    match = match_one_to_one(np.array([95, 102, 300, 900]), np.array([100, 310, 600]), tolerance=20)
    np.testing.assert_array_equal(match, [-1, 0, 1, -1])


def test_nearest_pair_has_priority_and_the_other_detection_takes_the_next_reference():
    match = match_one_to_one(np.array([100, 112]), np.array([111, 90]), tolerance=15)
    np.testing.assert_array_equal(match, [1, 0])


def test_match_with_empty_inputs():
    np.testing.assert_array_equal(match_one_to_one(np.array([1, 2]), np.empty(0), 5), [-1, -1])
    assert len(match_one_to_one(np.empty(0), np.array([1]), 5)) == 0


def test_gate_errors_match_only_the_detections_that_pass():
    detections = np.array([100, 108, 500, 700])
    references = np.array([101, 500, 900])
    assert gate_errors(detections, np.ones(4, dtype=bool), references, 10) == (2, 1)
    # The gate removes the best detection of the first tap: the second detection takes its place.
    assert gate_errors(detections, np.array([False, True, False, True]), references, 10) == (1, 2)
    assert gate_errors(detections, np.zeros(4, dtype=bool), references, 10) == (0, 3)


def test_events_merge_detections_within_the_tolerance_of_the_first_one():
    times = np.array([1.050, 1.000, 1.020, 2.000, 1.031])
    np.testing.assert_array_equal(merge_events(times, 0.03), [1, 0, 0, 2, 1])


def test_event_gate_needs_the_microphone_and_enough_boards():
    microphone = np.array([20.0, 40.0, 40.0, 40.0])
    imu = np.array([[30.0, 30.0], [30.0, 5.0], [30.0, np.nan], [30.0, 25.0]])
    np.testing.assert_array_equal(event_gate(microphone, imu, 35.0, 12.0, 2), [False, False, False, True])
    np.testing.assert_array_equal(event_gate(microphone, imu, 15.0, 12.0, 1), [True, True, True, True])
    np.testing.assert_array_equal(event_gate(microphone, imu, 35.0, 0.0, 0), [False, True, True, True])
