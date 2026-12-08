"""Time synchronisation of several boards from the USB start-of-frame (SOF) packets.

All full-speed devices on one USB bus receive the same SOF packet every millisecond. "One USB
bus" is the bus that `lsusb -t` shows under one root hub. On a host with an EHCI controller, the
full-speed devices on its root ports go to a companion controller, and each companion controller
has its own frame counter. Each packet has a frame number that counts from 0 to 2047. The firmware records, with a hardware
timer at 16 MHz, when each audio block ended and when the latest SOF packet arrived (see
`firmware/acquisition/src/sync.rs`). Each sync frame holds these two times and the frame number.

This module turns them into one linear map per board and per take:

    audio sample index  ->  board timer ticks  ->  USB frame number

The frame number is the shared clock. One frame is one millisecond of the host clock. The origin
of the shared time is arbitrary (the first frame number seen by the reference board): only the
differences between boards of the same take mean something.

What limits the precision:

- The timer resolution is 62.5 ns. The SOF packet reaches the timer through a path that is
  synchronised to the 16 MHz clock. The delay of this path can change by about one bit time
  (83 ns) from one board to another. The data sheet does not give it.
- The host controller sends each SOF packet with a jitter. The fit averages this jitter over
  hundreds of packets, so it drops with the square root of their number.
- The boards must be on the same USB bus. A hub adds a delay and a jitter to the packets that it
  sends to its devices. The delay should be the same for the devices on that hub, but this is not
  measured: a hub with one transaction translator per port can have one delay per port. The
  delay differs from the delay of a device on another port of the computer.
- The firmware sends the index of each block as the hardware counts it. A microphone overrun
  loses a block without a gap in the sequence numbers. The index shows it, and the fit keeps the
  right time for the blocks after the loss.
- The audio buffer end event of the microphone has a constant delay after the last sample. This
  delay is the same on every board, so it cancels in a time difference.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .protocol import SYNC_TIMER_HZ

BLOCK = 256  # audio samples per block (and per sync frame)
FRAME_WRAP = 2048  # the USB frame number has 11 bits
FS = 16_000
TICKS_PER_FRAME = SYNC_TIMER_HZ // 1000  # nominal timer ticks in one USB frame
TICKS_PER_SAMPLE = SYNC_TIMER_HZ // FS
TICK_WRAP = 1 << 32
MAX_SOF_LAG_TICKS = 32 * TICKS_PER_FRAME  # the SOF packet of a sync frame is within a few frames of the block end
MIN_POINTS = 8  # fewest sync frames for a fit
CLIP_SIGMA = 5.0  # a point further than this many robust standard deviations from the line is an outlier
CLIP_FLOOR_TICKS = 64.0  # ... and further than 4 us, so that perfect data does not reject everything

ALIGN_TOLERANCE_MS = 20.0  # `align` must find the boards this close to each other (a few ms are normal)
MAX_REJECTED_FRACTION = 0.10  # a fit that rejects more than this share of the sync frames is not reliable
WARN_REJECTED_FRACTION = 0.02  # ... and a fit that rejects more than this share gets a warning

SYNC_FIELDS = ("sync_seq", "sync_end_ticks", "sync_frame", "sync_sof_ticks")


def lower_envelope_fit(sample_index: np.ndarray, host_time: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit host arrival time to sample index with a lower-envelope line.

    The transfer delay is non-negative. The lower envelope therefore estimates the audio clock
    without treating callback delay as clock drift. The residual spread is about 0.1 ms for the
    recorded take. Return slope in seconds per sample, intercept in seconds, and residuals.
    """
    sample_index = np.asarray(sample_index, dtype=np.float64)
    host_time = np.asarray(host_time, dtype=np.float64)
    if len(sample_index) < 20 or len(np.unique(sample_index)) < 2:
        raise ValueError("lower-envelope host-time fit needs at least 20 audio blocks and two distinct sample indices")
    keep = np.ones(len(sample_index), dtype=bool)
    for _ in range(10):
        slope, intercept = np.polyfit(sample_index[keep], host_time[keep], 1)
        residual = host_time - (slope * sample_index + intercept)
        keep = residual <= np.percentile(residual, 5.0)
    slope, intercept = np.polyfit(sample_index[keep], host_time[keep], 1)
    return float(slope), float(intercept), host_time - (slope * sample_index + intercept)


@dataclass
class BoardClock:
    """The clock maps of one board in one take.

    Sample indices are positions in the `audio` array of the recording. The map goes through the
    hardware block index, so a dropped block or a block lost to an overrun does not shift the
    time of the next samples.
    """

    audio_block: np.ndarray  # (blocks,) hardware block index of each recorded block
    sample_origin: float  # virtual sample number (256 * hardware block index + position in block)
    sample_ticks: float  # timer ticks of that sample
    ticks_per_sample: float  # about 1000 (16 MHz / 16 kHz)
    frame_origin: float  # unwrapped USB frame number
    frame_ticks: float  # timer ticks of that frame
    ticks_per_frame: float  # about 16000
    audio_rms_us: float  # spread of the block end times around their line
    usb_rms_us: float  # spread of the SOF times around their line (includes the slow drift of the host frame clock)
    points: int  # sync frames used for the audio fit
    sof_points: int  # sync frames used for the SOF fit
    rejected: int  # sync frames rejected as outliers (in either fit)
    hidden_lost: int = 0  # blocks lost to an overrun, that the sequence numbers do not show
    reliable: bool = True  # False if the fit rejected too many sync frames or found jumps of whole blocks
    warnings: list[str] = field(default_factory=list)  # what to tell the user about this fit
    frame_offset: float = 0.0  # added to the unwrapped frame number, a multiple of 2048 (see `align`)
    host_origin: float | None = None  # virtual sample number of the host time fit
    host_time: float | None = None  # host time (s) at that sample
    host_per_sample: float | None = None  # host seconds per sample
    # Fast spread of the SOF times: rms difference of consecutive residuals, divided by the square
    # root of 2 (NaN with fewer than 2 points). A slow drift of the host frame clock is the same for
    # all boards and cancels in the time differences. It changes `usb_rms_us` but not this value.
    # Limitation: a delay that changes slowly on one board only does not show here either. Only the
    # tap differences of `scripts/sync_check.py` show it.
    usb_jitter_us: float = float("nan")

    @property
    def audio_ppm(self) -> float:
        """Rate of the audio clock against the board timer, in parts per million.

        The microphone and the timer use the same 32 MHz crystal, so this is close to zero (a few
        parts per million). A large value means a wrong fit.
        """
        return (self.ticks_per_sample / TICKS_PER_SAMPLE - 1) * 1e6

    @property
    def usb_ppm(self) -> float:
        """Rate of the board timer against the host frame clock (1 ms), in parts per million."""
        return (self.ticks_per_frame / TICKS_PER_FRAME - 1) * 1e6

    def virtual_sample(self, index) -> np.ndarray:
        """Sample number counted from the first block of the session, for sample indices of the array.

        Indices may be fractional and may lie outside of the recording (they then follow the
        first or the last block).
        """
        index = np.asarray(index, dtype=np.float64)
        block = np.clip(np.floor(index / BLOCK), 0, len(self.audio_block) - 1).astype(np.int64)
        return BLOCK * self.audio_block[block].astype(np.float64) + (index - BLOCK * block)

    def ticks(self, index) -> np.ndarray:
        """Board timer ticks (unwrapped) of the sample indices."""
        return self.sample_ticks + self.ticks_per_sample * (self.virtual_sample(index) - self.sample_origin)

    def frames(self, index) -> np.ndarray:
        """Shared time in USB frames (milliseconds) of the sample indices."""
        ticks = self.ticks(index)
        return self.frame_origin + (ticks - self.frame_ticks) / self.ticks_per_frame + self.frame_offset

    def host_frames(self, host_time) -> np.ndarray:
        """Shared time in USB frames of host times (the `audio_host_time` clock), or NaN without host times."""
        if self.host_time is None:
            return np.full(np.shape(host_time), np.nan)
        virtual = self.host_origin + (np.asarray(host_time) - self.host_time) / self.host_per_sample
        ticks = self.sample_ticks + self.ticks_per_sample * (virtual - self.sample_origin)
        return self.frame_origin + (ticks - self.frame_ticks) / self.ticks_per_frame + self.frame_offset


def unwrap_ticks(end_ticks: np.ndarray, sof_ticks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove the 32-bit wrap of the timer ticks.

    `end_ticks` must be in time order, less than 134 s apart. A SOF time is unwrapped relative to
    the block end time of its own sync frame (they are a few milliseconds apart).
    Returns three int64 arrays: the unwrapped end ticks, the unwrapped SOF ticks, and the signed
    time from the block end to the SOF packet (negative if the SOF packet is earlier).
    """
    end = np.asarray(end_ticks, dtype=np.int64)
    step = (np.diff(end) + TICK_WRAP // 2) % TICK_WRAP - TICK_WRAP // 2  # forward steps below 134 s
    end_u = end[0] + np.concatenate(([0], np.cumsum(step)))
    lag = (np.asarray(sof_ticks, dtype=np.int64) - end + TICK_WRAP // 2) % TICK_WRAP - TICK_WRAP // 2
    return end_u, end_u + lag, lag


def unwrap_frames(frames: np.ndarray, sof_ticks: np.ndarray) -> np.ndarray:
    """Remove the wrap of the 11-bit frame numbers, with the timer as guide.

    Between two sync frames, the timer says how many frames passed (to a fraction of a
    frame), so the number of wraps is unambiguous even after many dropped blocks.
    """
    frames = np.asarray(frames, dtype=np.float64)
    expected = np.diff(np.asarray(sof_ticks, dtype=np.float64)) / TICKS_PER_FRAME
    step = np.diff(frames)
    step += FRAME_WRAP * np.round((expected - step) / FRAME_WRAP)
    return frames[0] + np.concatenate(([0.0], np.cumsum(step)))


def robust_line(x: np.ndarray, y: np.ndarray, iterations: int = 10) -> tuple[float, float, np.ndarray]:
    """Fit y = a + b x, ignoring outliers.

    Starts from the median slope, then fits by least squares and rejects the points that are
    more than `CLIP_SIGMA` robust standard deviations (and `CLIP_FLOOR_TICKS`) away from the
    line, until the set of points stops changing. Returns (a, b, mask of the points used), with
    `a` at x = 0.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0, y0 = x[0], y[0]
    xc, yc = x - x0, y - y0
    dx = np.diff(xc)
    slope = float(np.median(np.diff(yc)[dx != 0] / dx[dx != 0]))
    intercept = float(np.median(yc - slope * xc))
    mask = np.ones(len(x), dtype=bool)
    for _ in range(iterations):
        residual = yc - (intercept + slope * xc)
        used = residual[mask]
        sigma = 1.4826 * np.median(np.abs(used - np.median(used)))
        new = np.abs(residual) <= max(CLIP_SIGMA * sigma, CLIP_FLOOR_TICKS)
        if new.sum() < 2:
            break
        intercept, slope = (float(v) for v in np.polynomial.polynomial.polyfit(xc[new], yc[new], 1))
        if np.array_equal(new, mask):
            break
        mask = new
    return y0 + intercept - slope * x0, slope, mask


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """`robust_line` plus the rms residual of the used points, in the unit of y."""
    a, b, mask = robust_line(x, y)
    residual = y[mask] - (a + b * x[mask])
    return a, b, mask, float(np.sqrt(np.mean(residual**2)))


def fit_clock(
    audio_seq: np.ndarray,
    sync_seq: np.ndarray,
    sync_end_ticks: np.ndarray,
    sync_frame: np.ndarray,
    sync_sof_ticks: np.ndarray,
    audio_host_time: np.ndarray | None = None,
    sync_block: np.ndarray | None = None,
) -> BoardClock | None:
    """Fit the clock maps of one board from the arrays of its recording.

    `sync_seq` is the sequence number of the audio block of each sync frame, `sync_block` the
    hardware block index (the first field of the sync payload). Without `sync_block`, the
    index is the sequence number (a recording without overruns, or an earlier format).

    Returns None if there are fewer than `MIN_POINTS` usable sync frames. Check `reliable` and
    `warnings` of the result.
    """
    audio_seq = np.asarray(audio_seq, dtype=np.int64)
    order = np.argsort(np.asarray(sync_seq, dtype=np.int64), kind="stable")
    seq = np.asarray(sync_seq, dtype=np.int64)[order]
    block = seq if sync_block is None else np.asarray(sync_block, dtype=np.int64)[order]
    end = np.asarray(sync_end_ticks, dtype=np.int64)[order]
    sof = np.asarray(sync_sof_ticks, dtype=np.int64)[order]
    frame = np.asarray(sync_frame, dtype=np.int64)[order] % FRAME_WRAP
    if len(seq) < MIN_POINTS or len(audio_seq) == 0:
        return None
    end_u, sof_u, lag = unwrap_ticks(end, sof)
    valid = np.abs(lag) <= MAX_SOF_LAG_TICKS
    if valid.sum() < MIN_POINTS:
        return None
    seq, block, end_u, sof_u, frame = seq[valid], block[valid], end_u[valid], sof_u[valid], frame[valid]
    unwrapped_frame = unwrap_frames(frame, sof_u)

    # The hardware index of each recorded block: the offset to the sequence number only grows, at
    # each overrun. A block without a sync frame takes the offset of the sync frame before it.
    offset = block - seq
    audio_block = audio_seq + offset[np.clip(np.searchsorted(seq, audio_seq, side="right") - 1, 0, None)]

    sample_end = BLOCK * (block + 1).astype(np.float64)  # the sample number at the end of each block
    a_audio, b_audio, ok_audio, rms_audio = _fit_line(sample_end, end_u.astype(np.float64))
    a_usb, b_usb, ok_usb, rms_usb = _fit_line(unwrapped_frame, sof_u.astype(np.float64))
    if b_audio <= 0 or b_usb <= 0:
        return None

    sample_origin = float(sample_end[ok_audio].mean())
    frame_origin = float(unwrapped_frame[ok_usb].mean())
    clock = BoardClock(
        audio_block=audio_block,
        sample_origin=sample_origin,
        sample_ticks=a_audio + b_audio * sample_origin,
        ticks_per_sample=b_audio,
        frame_origin=frame_origin,
        frame_ticks=a_usb + b_usb * frame_origin,
        ticks_per_frame=b_usb,
        audio_rms_us=rms_audio / SYNC_TIMER_HZ * 1e6,
        usb_rms_us=rms_usb / SYNC_TIMER_HZ * 1e6,
        points=int(ok_audio.sum()),
        sof_points=int(ok_usb.sum()),
        rejected=int((~ok_audio).sum() + (~ok_usb).sum()) + int((~valid).sum()),
        hidden_lost=int(offset.max() - offset.min()),
    )
    usb_residual = sof_u[ok_usb] - (a_usb + b_usb * unwrapped_frame[ok_usb])
    if len(usb_residual) > 1:
        clock.usb_jitter_us = float(np.sqrt(np.mean(np.diff(usb_residual) ** 2) / 2)) / SYNC_TIMER_HZ * 1e6
    _check_fit(clock, len(valid), int((~valid).sum()), ok_audio, ok_usb, sample_end, end_u, a_audio, b_audio)
    if audio_host_time is not None and len(audio_host_time) == len(audio_seq):
        host_x = BLOCK * (audio_block + 1).astype(np.float64)
        host_y = np.asarray(audio_host_time, dtype=np.float64)
        # Host seconds are scaled to timer ticks, so that the clipping floor of `robust_line` applies.
        a_host, b_host, ok_host = robust_line(host_x, host_y * SYNC_TIMER_HZ)
        if b_host > 0 and ok_host.sum() >= MIN_POINTS:
            clock.host_origin = sample_origin
            clock.host_time = (a_host + b_host * sample_origin) / SYNC_TIMER_HZ
            clock.host_per_sample = b_host / SYNC_TIMER_HZ
    return clock


def _check_fit(clock, total, invalid, ok_audio, ok_usb, sample_end, end_u, a_audio, b_audio) -> None:
    """Set `reliable` and `warnings` of a fit from the points that it rejected."""
    n = total - invalid  # the points that went into the fits
    rejected_audio, rejected_usb = int((~ok_audio).sum()), int((~ok_usb).sum())
    if clock.hidden_lost:
        clock.warnings.append(
            f"{clock.hidden_lost} audio blocks lost to a microphone overrun (the sequence numbers do not show it)"
        )
    if invalid:
        clock.warnings.append(f"{invalid} sync frames with a SOF time far from the block end time")
    for name, count in (("block end times", rejected_audio), ("SOF times", rejected_usb)):
        if count > WARN_REJECTED_FRACTION * n:
            clock.warnings.append(f"{count} of {n} {name} rejected as outliers")
        if count > MAX_REJECTED_FRACTION * n:
            clock.reliable = False
    # A block missing from the index puts the later points on a parallel line, one or more blocks
    # (16 ms each) away. The fit keeps the larger part and rejects the rest at whole blocks.
    if rejected_audio:
        block_ticks = b_audio * BLOCK
        residual = end_u[~ok_audio] - (a_audio + b_audio * sample_end[~ok_audio])
        whole = np.round(residual / block_ticks)
        jumps = (whole != 0) & (np.abs(residual - whole * block_ticks) <= 0.05 * block_ticks)
        if jumps.sum() >= max(2, rejected_audio // 2):
            clock.warnings.append("block end times jump by whole blocks: a block is missing from the block index")
            clock.reliable = False


def fit_take(data: Mapping) -> BoardClock | None:
    """Clock of one board from the fields of its .npz file (an `np.load` result or a dict).

    Returns None for a recording without sync frames (recorded before the synchronisation, or
    with an old firmware) or with too few of them.
    """
    if not all(name in data for name in SYNC_FIELDS) or "seq" not in data:
        return None
    return fit_clock(
        data["seq"],
        data["sync_seq"],
        data["sync_end_ticks"],
        data["sync_frame"],
        data["sync_sof_ticks"],
        data.get("audio_host_time"),
        data.get("sync_block"),
    )


def align(clocks: Mapping[str, BoardClock], reference: str | None = None) -> dict[str, float]:
    """Put the unwrapped frame numbers of all boards on the same 2048-frame period.

    The frame number wraps every 2.048 s, and each board starts counting from its own first sync
    frame, so two boards can differ by a whole number of periods. The host arrival times of the
    audio blocks (`audio_host_time`, about 1 ms accurate) tell which one. Sets `frame_offset`
    of each clock. Returns, per board, the remaining difference to the reference in frames
    (milliseconds): it must be within `ALIGN_TOLERANCE_MS`. A larger value means that the
    alignment failed. A board without host times is left unchanged and gets NaN. Use
    `usable` to check a clock and these results.
    """
    names = list(clocks)
    reference = reference or names[0]
    ref = clocks[reference]
    ref.frame_offset = 0.0
    out = {reference: 0.0}
    for name in names:
        if name == reference:
            continue
        clock = clocks[name]
        clock.frame_offset = 0.0
        if ref.host_time is None or clock.host_time is None:
            out[name] = float("nan")
            continue
        # A host time inside both recordings: the middle of the reference recording.
        h = ref.host_time + ref.host_per_sample * (BLOCK * ref.audio_block[len(ref.audio_block) // 2] - ref.host_origin)
        difference = float(ref.host_frames(h) - clock.host_frames(h))
        clock.frame_offset = FRAME_WRAP * round(difference / FRAME_WRAP)
        out[name] = difference - clock.frame_offset
    return out


def usable(clocks: Mapping[str, BoardClock], residuals: Mapping[str, float]) -> list[str]:
    """Reasons why the shared time of these clocks cannot be trusted. Empty if it can.

    `residuals` is the result of `align(clocks)`.
    """
    reasons = [f"board {b}: {w}" for b, c in clocks.items() if not c.reliable for w in c.warnings]
    for b, r in residuals.items():
        if not np.isfinite(r):
            reasons.append(f"board {b}: no host arrival times to align it with the other boards")
        elif abs(r) > ALIGN_TOLERANCE_MS:
            reasons.append(f"board {b}: aligned {r:+.0f} ms from the host arrival times")
    return reasons


def delay_samples(reference: np.ndarray, other: np.ndarray, max_lag: int = 160) -> tuple[float, float]:
    """Delay of `other` against `reference`, in samples, by cross-correlation of two windows.

    The two windows must have the same length and cover the same event. Returns (lag, peak):
    `other[n + lag]` matches `reference[n]`, with `lag` refined to a fraction of a sample by a
    parabola through the three points around the peak, and `peak` the normalised correlation
    (1 for identical waveforms). The mean of each window is removed.
    """
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(other, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    n = len(a)
    size = 1 << (2 * n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    lags = np.arange(-max_lag, max_lag + 1)
    values = corr[lags % size]
    norm = np.sqrt(np.sum(a * a) * np.sum(b * b))
    i = int(np.argmax(values))
    lag = float(lags[i])
    if 0 < i < len(values) - 1:
        left, mid, right = values[i - 1], values[i], values[i + 1]
        denominator = left - 2 * mid + right
        if denominator != 0:
            lag += 0.5 * (left - right) / denominator
    return lag, float(values[i] / norm) if norm > 0 else 0.0
