//! Energy detector on the high-pass microphone signal.
//!
//! The host detector (`touchwood.taps.detect_onsets`) compares the energy of frames of 2 ms with the
//! median of the take, and the gate of `host/RESULTS.md` ("Tap detection") keeps a detection only if
//! its 300 Hz high-pass level is at least 40 dB above the median. A device does not have the median
//! of the take. This detector follows the median with a running estimate and applies the 40 dB gate
//! before the refractory period, so a low-frequency event cannot start the refractory period.

/// Second-order Butterworth high-pass filter at 300 Hz for 16 kHz, as `touchwood.taps.causal_high_pass`.
///
/// The coefficients come from `scipy.signal.butter(2, 300, "highpass", fs=16000, output="sos")`.
#[derive(Clone, Copy)]
pub struct HighPass {
    s1: f32,
    s2: f32,
}

const B0: f32 = 0.920_066_158_429_167_8;
const B1: f32 = -1.840_132_316_858_335_7;
const B2: f32 = 0.920_066_158_429_167_8;
const A1: f32 = -1.833_732_658_924_647_7;
const A2: f32 = 0.846_531_974_792_023_5;

impl HighPass {
    /// A filter at rest for the constant input `level`: the output starts at zero, without a step.
    pub const fn at_rest(level: f32) -> Self {
        Self {
            s1: -B0 * level,
            s2: B2 * level,
        }
    }

    /// Filter one sample (transposed direct form II).
    #[inline]
    pub fn step(&mut self, x: f32) -> f32 {
        let y = B0 * x + self.s1;
        self.s1 = B1 * x - A1 * y + self.s2;
        self.s2 = B2 * x - A2 * y;
        y
    }
}

/// Options of the detector.
#[derive(Clone, Copy)]
pub struct DetectorOptions {
    /// A tap needs a frame level at least this far above the noise floor, in dB.
    pub threshold_db: f32,
    /// Frames (2 ms each) after a tap in which no other tap starts.
    pub refractory_frames: u32,
    /// Frames at the start of the stream without detection, while the noise floor settles.
    pub warm_up_frames: u32,
    /// Smallest step of the noise floor for each frame, in dB.
    pub floor_step_db: f32,
    /// The first steps of the noise floor are `floor_gain_db / frame number`, so the floor settles fast.
    pub floor_gain_db: f32,
}

impl DetectorOptions {
    pub const DEFAULT: Self = Self {
        threshold_db: 40.0,
        refractory_frames: 125, // 0.25 s
        warm_up_frames: 500,    // 1 s
        floor_step_db: 0.005,
        floor_gain_db: 10.0,
    };
}

/// Finds the frames where a tap starts.
pub struct Detector {
    options: DetectorOptions,
    frames: u32,
    floor_db: f32,
    above: bool,
    since_tap: u32,
}

impl Detector {
    pub const fn new(options: DetectorOptions) -> Self {
        Self {
            options,
            frames: 0,
            floor_db: 0.0,
            above: false,
            since_tap: u32::MAX,
        }
    }

    /// Running estimate of the median frame level, in dB.
    pub fn floor_db(&self) -> f32 {
        self.floor_db
    }

    /// Add the level of one frame. Returns true if a tap starts in this frame.
    pub fn frame(&mut self, level_db: f32) -> bool {
        // Median by stochastic approximation: one step up above the estimate, one step down below it.
        if self.frames == 0 {
            self.floor_db = level_db;
        } else {
            let step = (self.options.floor_gain_db / self.frames as f32).max(self.options.floor_step_db);
            if level_db > self.floor_db {
                self.floor_db += step;
            } else if level_db < self.floor_db {
                self.floor_db -= step;
            }
        }
        self.frames = self.frames.saturating_add(1);
        self.since_tap = self.since_tap.saturating_add(1);

        let above = level_db >= self.floor_db + self.options.threshold_db;
        let rising = above && !self.above;
        self.above = above;
        if rising && self.frames > self.options.warm_up_frames && self.since_tap >= self.options.refractory_frames {
            self.since_tap = 0;
            return true;
        }
        false
    }
}

/// Level of a frame in dB from the sum of its squared samples, as `touchwood.board.energy_db`.
pub fn frame_level_db(sum_of_squares: f32, samples: usize) -> f32 {
    10.0 * libm::log10f(sum_of_squares / samples as f32 + 1e-9)
}

/// Samples on each side of the coarse onset that the picker searches (15 ms).
pub const PICK_HALF_WINDOW: usize = 240;
/// Samples of noise before the search window (35 ms).
pub const PICK_NOISE: usize = 560;
/// Samples after a crossing in which the signal must reach 30 % of the peak (3 ms).
pub const PICK_MAIN: usize = 48;
const PICK_NOISE_FACTOR: f32 = 8.0;
const PICK_PEAK_FRACTION: f32 = 0.05;

/// Sample-level onset, as `touchwood.taps.pick_onset`.
///
/// `signal(i)` is the high-pass sample `i` of the span that the picker reads: the noise, the search
/// window and `PICK_MAIN` samples after it (`PICK_NOISE + 2 * PICK_HALF_WINDOW + PICK_MAIN` samples).
/// The span starts `PICK_NOISE + PICK_HALF_WINDOW` samples before the coarse onset. Returns the onset as a fractional
/// index in the span, or `None` if no sample passes the test.
pub fn pick_onset(signal: impl Fn(usize) -> f32) -> Option<f32> {
    let mut sum = 0.0f32;
    for i in 0..PICK_NOISE {
        sum += signal(i);
    }
    let mean = sum / PICK_NOISE as f32;
    let mut squares = 0.0f32;
    for i in 0..PICK_NOISE {
        let deviation = signal(i) - mean;
        squares += deviation * deviation;
    }
    let deviation = libm::sqrtf(squares / PICK_NOISE as f32) + 1e-9;
    let level = |i: usize| libm::fabsf(signal(PICK_NOISE + i) - mean);

    let search = 2 * PICK_HALF_WINDOW;
    let mut peak = 0.0f32;
    for i in 0..search {
        peak = peak.max(level(i));
    }
    let threshold = (PICK_NOISE_FACTOR * deviation).max(PICK_PEAK_FRACTION * peak);
    // The first crossing followed within 3 ms by 30 % of the peak: a weak contact before the tap
    // does not reach this level.
    for i in 1..search {
        if level(i) <= threshold {
            continue;
        }
        let mut main = 0.0f32;
        for j in i..i + PICK_MAIN {
            main = main.max(level(j));
        }
        if main >= 0.3 * peak {
            let (before, after) = (level(i - 1), level(i));
            return Some((PICK_NOISE + i - 1) as f32 + (threshold - before) / (after - before));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_high_pass_filter_removes_a_constant_level() {
        let mut filter = HighPass::at_rest(1234.0);
        for _ in 0..100 {
            assert!(filter.step(1234.0).abs() < 1e-2);
        }
    }

    #[test]
    fn the_detector_finds_one_tap_and_waits_for_the_refractory_period() {
        let mut detector = Detector::new(DetectorOptions::DEFAULT);
        let mut detections = [0u32; 8];
        let mut count = 0;
        for frame in 0..2_000u32 {
            // Noise near 0 dB. Bursts of 50 dB at frames 100 (warm-up), 800, 850 (refractory) and 1000.
            let noise = if frame % 2 == 0 { 0.5 } else { -0.5 };
            let burst = [100, 800, 850, 1000].iter().any(|&start| (start..start + 5).contains(&frame));
            if detector.frame(if burst { 50.0 } else { noise }) {
                detections[count] = frame;
                count += 1;
            }
        }
        assert_eq!(&detections[..count], &[800, 1000]);
        assert!(detector.floor_db().abs() < 1.0);
    }

    #[test]
    fn the_picker_finds_the_first_crossing_of_the_attack() {
        // Noise of +-1, then an attack that starts at sample 900 and rises by 100 per sample.
        let signal = |index: usize| {
            let noise = if index % 2 == 0 { 1.0 } else { -1.0 };
            if index < 900 {
                noise
            } else {
                noise + 100.0 * (index - 899) as f32
            }
        };
        // The search window ends at sample 1040, where the level is 14 000. The threshold is 5 % of
        // this peak (700), above 8 noise deviations: the level crosses it at sample 906.
        let onset = pick_onset(signal).unwrap();
        assert!((905.0..907.0).contains(&onset), "{onset}");
        assert!(pick_onset(|index| if index % 2 == 0 { 1.0 } else { -1.0 }).is_none());
    }
}
