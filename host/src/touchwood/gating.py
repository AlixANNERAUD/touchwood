"""One-to-one matching of tap detections and count of the errors of a gate.

A *gate* is a condition that a detection of the energy detector must also pass, for example a
minimum accelerometer level.
"""

from __future__ import annotations

import numpy as np


def match_one_to_one(detections: np.ndarray, references: np.ndarray, tolerance: float) -> np.ndarray:
    """For each detection, the index of its reference, or -1.

    The nearest pair within `tolerance` takes priority. Each detection and each reference is in at
    most one pair.
    """
    match = np.full(len(detections), -1)
    if not len(detections) or not len(references):
        return match
    distance = np.abs(np.asarray(detections, float)[:, None] - np.asarray(references, float)[None, :])
    rows, columns = np.nonzero(distance <= tolerance)
    used = np.zeros(len(references), dtype=bool)
    for pair in np.argsort(distance[rows, columns], kind="stable"):
        row, column = rows[pair], columns[pair]
        if match[row] < 0 and not used[column]:
            match[row] = column
            used[column] = True
    return match


def gate_errors(
    detections: np.ndarray, passes: np.ndarray, references: np.ndarray, tolerance: float
) -> tuple[int, int]:
    """Number of false detections and of missed references after the gate.

    The match uses only the detections that pass the gate.
    """
    match = match_one_to_one(np.asarray(detections)[passes], references, tolerance)
    return int((match < 0).sum()), int(len(references) - (match >= 0).sum())


def merge_events(times: np.ndarray, tolerance: float) -> np.ndarray:
    """Event number of each detection time.

    An event starts at its first detection. It includes each later detection that is not more than
    `tolerance` after the first one.
    """
    event = np.zeros(len(times), dtype=int)
    number, start = -1, -np.inf
    for i in np.argsort(times, kind="stable"):
        if times[i] - start > tolerance:
            number, start = number + 1, times[i]
        event[i] = number
    return event


def event_gate(
    microphone_db: np.ndarray,
    imu_db: np.ndarray,
    microphone_threshold: float,
    imu_threshold: float,
    boards_required: int,
) -> np.ndarray:
    """Events that pass the gate.

    `microphone_db` is the highest microphone level of the detections of each event. `imu_db` has one
    row per event and one column per board. An event passes if its microphone level is sufficient and
    at least `boards_required` boards reach the accelerometer threshold. NaN never reaches it.
    """
    return (microphone_db >= microphone_threshold) & ((imu_db >= imu_threshold).sum(axis=1) >= boards_required)
