//! Cuts the microphone and IMU windows of each tap from the two sensor streams.
//!
//! The windows follow `touchwood.dataset.load_recordings`:
//!
//! - the onset is the output of `pick_onset` on the causal high-pass signal;
//! - the microphone window starts `AUDIO_PRE` samples before the rounded onset;
//! - the IMU window starts `IMU_PRE` samples before the IMU sample at the onset time.
//!
//! The host maps a microphone sample to an IMU sample with two linear fits of timestamp against
//! sample index over the whole take. The device cannot wait for the end of a take. It uses the mean
//! offset of the latest timestamps of each stream, with the nominal microphone rate and the IMU rate
//! measured since the start.

use super::detect::{
    frame_level_db, pick_onset, Detector, DetectorOptions, HighPass, PICK_HALF_WINDOW, PICK_MAIN, PICK_NOISE,
};
use super::shared::{SharedClock, SyncPoint};
use super::{AUDIO_LEN, AUDIO_PRE, AUDIO_RATE, IMU_AXES, IMU_LEN, IMU_PRE, IMU_RATE};

/// Samples of one detector frame (2 ms).
pub const HOP: usize = 32;
/// Microphone samples that the capture keeps. The picker and the window need 1088 of them.
const AUDIO_RING: usize = 2048;
/// IMU samples that the capture keeps (about 1 s). The IMU stream can be this far ahead of the
/// microphone stream.
const IMU_RING: usize = 1024;
/// A tap without a complete IMU window this long after its onset is dropped, in microphone samples.
/// It must be shorter than the refractory period of the detector.
const IMU_DEADLINE: u64 = AUDIO_RATE as u64 / 5;
/// Microphone period in microseconds.
const AUDIO_PERIOD: f64 = 1e6 / AUDIO_RATE as f64;
/// IMU samples after which the measured IMU rate replaces the nominal rate.
const IMU_RATE_SAMPLES: u64 = 952;

/// One IMU sample in raw LSB.
pub type ImuSample = [i16; IMU_AXES];

/// The windows of one tap.
pub struct Tap {
    /// Onset as a fractional index in the microphone stream.
    pub onset: f64,
    /// False if the picker found no onset: the onset is then the start of the detection frame.
    pub picked: bool,
    /// Highest high-pass frame level in the 18 ms after the detection, in dB above the noise floor.
    pub level_db: f32,
    /// Onset on the shared clock of several boards (`shared::fixed_time`), if the capture gets sync
    /// points.
    pub shared_onset: Option<u32>,
    /// Index of the first sample of the IMU window in the IMU stream.
    pub imu_start: i64,
    pub audio: [i16; AUDIO_LEN],
    pub imu: [ImuSample; IMU_LEN],
}

/// Why the capture dropped a detected tap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dropped {
    /// No IMU timestamps: the IMU does not run.
    NoImuClock,
    /// The IMU window is older than the samples that the capture keeps.
    ImuTooOld,
    /// The IMU window was not complete in time.
    ImuTooLate,
    /// The microphone stream lost samples while the tap was pending.
    AudioGap,
    /// The IMU stream lost samples while the tap was pending.
    ImuGap,
}

/// Result of a call that adds samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Event {
    None,
    /// The windows of a tap are complete: read them with `Capture::tap`.
    Tap,
    Dropped(Dropped),
}

/// The latest (sample index, time) pairs of one stream.
struct Clock<const N: usize> {
    index: [f64; N],
    time: [f64; N],
    len: usize,
    next: usize,
}

impl<const N: usize> Clock<N> {
    const fn new() -> Self {
        Self {
            index: [0.0; N],
            time: [0.0; N],
            len: 0,
            next: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    fn push(&mut self, index: f64, time: f64) {
        self.index[self.next] = index;
        self.time[self.next] = time;
        self.next = (self.next + 1) % N;
        self.len = (self.len + 1).min(N);
    }

    /// Time of sample 0 in microseconds for the given sample period: the mean over the kept pairs.
    fn offset(&self, period: f64) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let mut sum = 0.0;
        for k in 0..self.len {
            sum += self.time[k] - self.index[k] * period;
        }
        Some(sum / self.len as f64)
    }
}

enum Stage {
    Idle,
    /// Wait for the samples that the picker reads. `coarse` is the first sample of the detection frame.
    Pick { coarse: u64, peak_db: f32, floor_db: f32 },
    /// Wait for the end of the microphone window that starts at `start`.
    Audio { start: u64 },
    /// Wait for the end of the IMU window.
    Imu { deadline: u64 },
}

pub struct Capture {
    high_pass: HighPass,
    detector: Detector,
    /// Microphone samples received.
    position: u64,
    raw: [i16; AUDIO_RING],
    high: [f32; AUDIO_RING],
    frame_sum: f32,
    audio_clock: Clock<16>,
    imu_clock: Clock<32>,
    shared: SharedClock,
    imu: [ImuSample; IMU_RING],
    /// IMU samples received.
    imu_count: u64,
    /// IMU sample count and time of the first timestamp, for the measured rate.
    imu_first: Option<(u64, f64)>,
    imu_period: f64,
    /// Timestamps wrap after about 71 minutes: `time` continues.
    last_timestamp: Option<u32>,
    time: i64,
    stage: Stage,
    tap: Tap,
}

impl Tap {
    /// A tap with empty windows.
    pub const fn empty() -> Self {
        Self {
            onset: 0.0,
            picked: false,
            level_db: 0.0,
            shared_onset: None,
            imu_start: 0,
            audio: [0; AUDIO_LEN],
            imu: [[0; IMU_AXES]; IMU_LEN],
        }
    }
}

impl Capture {
    pub const fn new(options: DetectorOptions) -> Self {
        Self {
            high_pass: HighPass::at_rest(0.0),
            detector: Detector::new(options),
            position: 0,
            raw: [0; AUDIO_RING],
            high: [0.0; AUDIO_RING],
            frame_sum: 0.0,
            audio_clock: Clock::new(),
            imu_clock: Clock::new(),
            shared: SharedClock::new(),
            imu: [[0; IMU_AXES]; IMU_RING],
            imu_count: 0,
            imu_first: None,
            imu_period: 1e6 / IMU_RATE,
            last_timestamp: None,
            time: 0,
            stage: Stage::Idle,
            tap: Tap::empty(),
        }
    }

    /// The windows of the latest tap. Valid after `Event::Tap`, until the next call that adds samples.
    pub fn tap(&self) -> &Tap {
        &self.tap
    }

    /// Running estimate of the median high-pass frame level, in dB.
    pub fn floor_db(&self) -> f32 {
        self.detector.floor_db()
    }

    /// Measured IMU sample rate in Hz (the nominal rate during the first second).
    pub fn imu_rate(&self) -> f64 {
        1e6 / self.imu_period
    }

    /// True if the capture has the sync points for a shared time.
    #[allow(dead_code)]
    pub fn shared_ready(&self) -> bool {
        self.shared.ready()
    }

    /// Measured timer ticks in one USB frame.
    #[allow(dead_code)]
    pub fn ticks_per_frame(&self) -> f64 {
        self.shared.ticks_per_frame()
    }

    /// Microphone samples received. Only `host/inference-check` reads it.
    #[allow(dead_code)]
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Microseconds on a clock that does not wrap, from a board timestamp.
    fn unwrap(&mut self, timestamp: u32) -> f64 {
        let Some(last) = self.last_timestamp else {
            self.last_timestamp = Some(timestamp);
            return self.time as f64;
        };
        let time = self.time + i64::from(timestamp.wrapping_sub(last) as i32);
        if time > self.time {
            self.time = time;
            self.last_timestamp = Some(timestamp);
        }
        time as f64
    }

    /// Forget the pending tap. Returns the event that reports it, if a tap was pending.
    fn drop_pending(&mut self, reason: Dropped) -> Event {
        let pending = !matches!(self.stage, Stage::Idle);
        self.stage = Stage::Idle;
        if pending {
            Event::Dropped(reason)
        } else {
            Event::None
        }
    }

    /// The microphone stream lost samples: forget the pending tap and the timestamps of the stream.
    pub fn audio_gap(&mut self) -> Event {
        self.audio_clock.clear();
        self.shared.audio_gap();
        self.drop_pending(Dropped::AudioGap)
    }

    /// The IMU stream lost samples: forget the pending tap, the timestamps and the measured rate.
    pub fn imu_gap(&mut self) -> Event {
        self.imu_clock.clear();
        self.imu_first = None;
        self.drop_pending(Dropped::ImuGap)
    }

    /// Add IMU samples in stream order. `timestamp` is the board time in microseconds when the newest
    /// sample of `samples` was the newest sample of the sensor, or `None` if more samples of the same
    /// read follow.
    pub fn push_imu(&mut self, samples: &[ImuSample], timestamp: Option<u32>) -> Event {
        for sample in samples {
            self.imu[(self.imu_count % IMU_RING as u64) as usize] = *sample;
            self.imu_count += 1;
        }
        if let Some(timestamp) = timestamp {
            if self.imu_count > 0 {
                let time = self.unwrap(timestamp);
                let newest = self.imu_count - 1;
                match self.imu_first {
                    None => self.imu_first = Some((newest, time)),
                    Some((first, first_time)) if newest - first >= IMU_RATE_SAMPLES && time > first_time => {
                        self.imu_period = (time - first_time) / (newest - first) as f64;
                    }
                    Some(_) => {}
                }
                self.imu_clock.push(newest as f64, time);
            }
        }
        self.finish_imu()
    }

    /// Add microphone samples in stream order. `timestamp` is the board time in microseconds at the end
    /// of the block. The block length must be a multiple of `HOP`. `sync` holds the hardware times of the
    /// block, for the shared clock of several boards.
    pub fn push_audio(&mut self, block: &[i16], timestamp: u32, sync: Option<&SyncPoint>) -> Event {
        let time = self.unwrap(timestamp);
        self.audio_clock.push((self.position + block.len() as u64) as f64, time);
        if let Some(point) = sync {
            self.shared.push(self.position + block.len() as u64, point);
        }
        let mut event = Event::None;
        for &sample in block {
            if self.position == 0 {
                self.high_pass = HighPass::at_rest(f32::from(sample));
            }
            let slot = (self.position % AUDIO_RING as u64) as usize;
            let high = self.high_pass.step(f32::from(sample));
            self.raw[slot] = sample;
            self.high[slot] = high;
            self.frame_sum += high * high;
            self.position += 1;
            if self.position % HOP as u64 == 0 {
                let level = frame_level_db(self.frame_sum, HOP);
                self.frame_sum = 0.0;
                let floor_db = self.detector.floor_db();
                let detected = self.detector.frame(level);
                match &mut self.stage {
                    Stage::Idle if detected => {
                        self.stage = Stage::Pick {
                            coarse: self.position - HOP as u64,
                            peak_db: level,
                            floor_db,
                        };
                    }
                    Stage::Pick { peak_db, .. } => *peak_db = peak_db.max(level),
                    _ => {}
                }
                let step = self.advance();
                if step != Event::None {
                    event = step;
                }
            }
        }
        event
    }

    /// Move the pending tap to its next stage when the microphone stream has the samples for it.
    fn advance(&mut self) -> Event {
        match self.stage {
            Stage::Idle => Event::None,
            Stage::Pick {
                coarse,
                peak_db,
                floor_db,
            } => {
                if self.position < coarse + (PICK_HALF_WINDOW + PICK_MAIN) as u64 {
                    return Event::None;
                }
                // The first second has no detection, so the span never starts before the stream.
                let span_start = coarse - (PICK_NOISE + PICK_HALF_WINDOW) as u64;
                let high = &self.high;
                let picked = pick_onset(|i| high[((span_start + i as u64) % AUDIO_RING as u64) as usize]);
                self.tap.picked = picked.is_some();
                self.tap.onset = match picked {
                    Some(offset) => span_start as f64 + f64::from(offset),
                    None => coarse as f64,
                };
                self.tap.level_db = peak_db - floor_db;
                let start = (libm::rint(self.tap.onset) as u64).saturating_sub(AUDIO_PRE as u64);
                self.stage = Stage::Audio { start };
                Event::None
            }
            Stage::Audio { start } => {
                if self.position < start + AUDIO_LEN as u64 {
                    return Event::None;
                }
                for (i, sample) in self.tap.audio.iter_mut().enumerate() {
                    *sample = self.raw[((start + i as u64) % AUDIO_RING as u64) as usize];
                }
                self.tap.shared_onset = self.shared.time(self.tap.onset);
                let (Some(audio_offset), Some(imu_offset)) = (
                    self.audio_clock.offset(AUDIO_PERIOD),
                    self.imu_clock.offset(self.imu_period),
                ) else {
                    self.stage = Stage::Idle;
                    return Event::Dropped(Dropped::NoImuClock);
                };
                let onset_time = audio_offset + self.tap.onset * AUDIO_PERIOD;
                let imu_index = (onset_time - imu_offset) / self.imu_period;
                self.tap.imu_start = libm::rint(imu_index) as i64 - IMU_PRE;
                self.stage = Stage::Imu {
                    deadline: libm::rint(self.tap.onset) as u64 + IMU_DEADLINE,
                };
                self.finish_imu()
            }
            Stage::Imu { .. } => self.finish_imu(),
        }
    }

    /// Complete the pending tap when the IMU stream has its window.
    fn finish_imu(&mut self) -> Event {
        let Stage::Imu { deadline } = self.stage else {
            return Event::None;
        };
        let start = self.tap.imu_start;
        let oldest = self.imu_count.saturating_sub(IMU_RING as u64);
        if start < oldest as i64 {
            self.stage = Stage::Idle;
            return Event::Dropped(Dropped::ImuTooOld);
        }
        let start = start as u64;
        if self.imu_count >= start + IMU_LEN as u64 {
            for (i, sample) in self.tap.imu.iter_mut().enumerate() {
                *sample = self.imu[((start + i as u64) % IMU_RING as u64) as usize];
            }
            self.stage = Stage::Idle;
            return Event::Tap;
        }
        if self.position > deadline {
            self.stage = Stage::Idle;
            return Event::Dropped(Dropped::ImuTooLate);
        }
        Event::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream with one tap: microphone blocks of 256 samples and one IMU frame of 10 samples for
    /// each 10 ms, at 1000 Hz. The IMU sample `n` holds the value `n` on its first axis.
    fn replay(tap_sample: u64, with_imu: bool) -> (Capture, [Event; 4], usize) {
        let mut capture = Capture::new(DetectorOptions::DEFAULT);
        let mut events = [Event::None; 4];
        let mut count = 0;
        let mut imu_sent = 0u64;
        let mut seed = 1u32;
        for block in 0..200u64 {
            let end_us = (block + 1) * 16_000;
            while with_imu && (imu_sent + 10) * 1000 <= end_us {
                let frame: [ImuSample; 10] = core::array::from_fn(|i| [(imu_sent + i as u64) as i16, 0, 0, 0, 0, 0]);
                imu_sent += 10;
                // The newest sample `imu_sent - 1` is read at the time of the next sample.
                let event = capture.push_imu(&frame, Some((imu_sent * 1000) as u32));
                if event != Event::None {
                    events[count] = event;
                    count += 1;
                }
            }
            let samples: [i16; 256] = core::array::from_fn(|i| {
                let index = block * 256 + i as u64;
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 28) as i16 - 8;
                if index >= tap_sample && index < tap_sample + 400 {
                    let age = (index - tap_sample) as f32;
                    noise + (8000.0 * libm::sinf(age * 0.9) * libm::expf(-age / 120.0)) as i16
                } else {
                    noise
                }
            });
            let event = capture.push_audio(&samples, end_us as u32, None);
            if event != Event::None {
                events[count] = event;
                count += 1;
            }
        }
        (capture, events, count)
    }

    #[test]
    fn a_tap_gives_its_two_windows() {
        let tap_sample = 32_000 + 77;
        let (capture, events, count) = replay(tap_sample, true);
        assert_eq!(&events[..count], &[Event::Tap]);
        let tap = capture.tap();
        assert!(tap.picked);
        assert!((tap.onset - tap_sample as f64).abs() < 3.0, "{}", tap.onset);
        assert!(tap.level_db > 40.0);
        // The microphone window starts `AUDIO_PRE` samples before the onset: the attack is at that index.
        let peak = tap.audio.iter().map(|sample| sample.unsigned_abs()).max().unwrap();
        let first = tap.audio.iter().position(|sample| sample.unsigned_abs() > peak / 4).unwrap();
        assert!((AUDIO_PRE..AUDIO_PRE + 6).contains(&first), "{first}");
        // The onset is at 2.0048 s. IMU sample n has the timestamp (n + 1) ms, so the onset is at
        // sample 2003.8, and the window starts `IMU_PRE` samples before sample 2004.
        assert!((tap.imu_start - 2000).abs() <= 1, "{}", tap.imu_start);
        assert_eq!(i64::from(tap.imu[0][0]), tap.imu_start);
        assert_eq!(i64::from(tap.imu[IMU_LEN - 1][0]), tap.imu_start + IMU_LEN as i64 - 1);
        assert!((capture.imu_rate() - 1000.0).abs() < 1.0);
    }

    #[test]
    fn a_gap_reports_a_pending_tap_only() {
        let mut capture = Capture::new(DetectorOptions::DEFAULT);
        assert_eq!(capture.imu_gap(), Event::None);
        assert_eq!(capture.audio_gap(), Event::None);
        capture.stage = Stage::Imu { deadline: 0 };
        assert_eq!(capture.imu_gap(), Event::Dropped(Dropped::ImuGap));
        assert_eq!(capture.imu_gap(), Event::None);
        capture.stage = Stage::Audio { start: 0 };
        assert_eq!(capture.audio_gap(), Event::Dropped(Dropped::AudioGap));
    }

    #[test]
    fn a_tap_without_imu_samples_is_dropped() {
        let (_, events, count) = replay(32_000, false);
        assert_eq!(&events[..count], &[Event::Dropped(Dropped::NoImuClock)]);
    }
}
