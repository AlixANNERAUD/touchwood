//! Model inputs from the windows of one tap, and the running statistics of their standardisation.
//!
//! The values follow `touchwood.features.prepare` and `scripts/train_single_board.py`:
//!
//! - the microphone window minus its mean, divided by its own peak;
//! - the log-energy `log10(peak + 1) / 4.5`, standardised;
//! - the IMU window in raw LSB, each axis standardised.
//!
//! The statistics are a count, a mean and a sum of squared deviations (M2) for each channel, as
//! `RunningStatistics` in `host/scripts/session_transfer.py`. They start from the statistics of the
//! training taps, with the weight of `PRIOR_TAPS` taps. Each tap is classified with the statistics of
//! the taps before it, and then updates them.

use super::capture::ImuSample;
use super::trained::{TRAINING_MEAN, TRAINING_VARIANCE};
use super::{AUDIO_LEN, IMU_AXES, IMU_LEN};

/// Channels of the statistics: the IMU axes, then the log-energy.
pub const CHANNELS: usize = IMU_AXES + 1;
const LOG_ENERGY: usize = IMU_AXES;
/// Maps the log peak of a signed 16-bit window to about [0, 1] (`touchwood.features.LOGE_SCALE`).
const LOG_ENERGY_SCALE: f32 = 4.5;
/// Weight of the training statistics, in taps. After this number of taps on the device, the taps of
/// the device and the training taps have the same weight.
pub const PRIOR_TAPS: f64 = 16.0;

/// Microphone input: `window` minus its mean, divided by its peak. Returns the log-energy.
pub fn audio_input(window: &[i16; AUDIO_LEN], out: &mut [f32; AUDIO_LEN]) -> f32 {
    let sum: i32 = window.iter().map(|&sample| i32::from(sample)).sum();
    let mean = sum as f32 / AUDIO_LEN as f32;
    let mut peak = 0.0f32;
    for (value, &sample) in out.iter_mut().zip(window) {
        *value = f32::from(sample) - mean;
        peak = peak.max(libm::fabsf(*value));
    }
    let peak = peak + 1e-6;
    for value in out.iter_mut() {
        *value /= peak;
    }
    libm::log10f(peak + 1.0) / LOG_ENERGY_SCALE
}

/// Running count, mean and M2 of each channel.
#[derive(Clone, Copy)]
pub struct Statistics {
    pub count: [f64; CHANNELS],
    pub mean: [f64; CHANNELS],
    pub m2: [f64; CHANNELS],
}

impl Statistics {
    /// The statistics of the training taps of the single-board model with the weight of `taps` taps.
    pub fn from_training(taps: f64) -> Self {
        Self::from_prior(&TRAINING_MEAN, &TRAINING_VARIANCE, taps)
    }

    /// Statistics with the given mean and variance of each channel, with the weight of `taps` taps.
    pub fn from_prior(mean: &[f64; CHANNELS], variance: &[f64; CHANNELS], taps: f64) -> Self {
        let mut statistics = Self {
            count: [0.0; CHANNELS],
            mean: *mean,
            m2: [0.0; CHANNELS],
        };
        for channel in 0..CHANNELS {
            let samples = if channel == LOG_ENERGY { 1.0 } else { IMU_LEN as f64 };
            statistics.count[channel] = taps * samples;
            statistics.m2[channel] = variance[channel] * statistics.count[channel];
        }
        statistics
    }

    /// Add `count` samples of one channel with the given mean and M2 (update for a group of samples).
    fn add(&mut self, channel: usize, count: f64, mean: f64, m2: f64) {
        let total = self.count[channel] + count;
        if total <= 0.0 {
            return;
        }
        let share = count / total;
        let delta = mean - self.mean[channel];
        self.m2[channel] += m2 + delta * delta * self.count[channel] * share;
        self.mean[channel] += delta * share;
        self.count[channel] = total;
    }

    /// Add the IMU window and the log-energy of one tap.
    pub fn update(&mut self, imu: &[ImuSample; IMU_LEN], log_energy: f32) {
        for axis in 0..IMU_AXES {
            let (mut sum, mut squares) = (0i64, 0i64);
            for sample in imu {
                let value = i64::from(sample[axis]);
                sum += value;
                squares += value * value;
            }
            let count = IMU_LEN as f64;
            let mean = sum as f64 / count;
            self.add(axis, count, mean, squares as f64 - sum as f64 * mean);
        }
        self.add(LOG_ENERGY, 1.0, f64::from(log_energy), 0.0);
    }

    /// Mean and standard deviation of one channel. An empty or constant channel has the scale 1.
    pub fn mean_scale(&self, channel: usize) -> (f64, f64) {
        let mean = self.mean[channel];
        let variance = self.m2[channel] / self.count[channel].max(1.0);
        let constant = self.count[channel] == 0.0 || variance <= 1e-12 * (mean * mean).max(1.0);
        (mean, if constant { 1.0 } else { libm::sqrt(variance) })
    }

    /// Standardised IMU input in the order of the model: sample by sample, 6 axes each.
    ///
    /// The host standardises in float64 and then converts to float32. The same arithmetic here gives
    /// the same int8 inputs. On the board it costs 600 software float64 divisions for each tap.
    pub fn imu_input(&self, imu: &[ImuSample; IMU_LEN], out: &mut [f32; IMU_LEN * IMU_AXES]) {
        for axis in 0..IMU_AXES {
            let (mean, scale) = self.mean_scale(axis);
            for (index, sample) in imu.iter().enumerate() {
                out[index * IMU_AXES + axis] = ((f64::from(sample[axis]) - mean) / scale) as f32;
            }
        }
    }

    /// Standardised log-energy.
    pub fn log_energy_input(&self, log_energy: f32) -> f32 {
        let (mean, scale) = self.mean_scale(LOG_ENERGY);
        ((f64::from(log_energy) - mean) / scale) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> Statistics {
        Statistics {
            count: [0.0; CHANNELS],
            mean: [0.0; CHANNELS],
            m2: [0.0; CHANNELS],
        }
    }

    fn window(seed: i16) -> [ImuSample; IMU_LEN] {
        core::array::from_fn(|index| {
            core::array::from_fn(|axis| seed * (axis as i16 + 1) + (index as i16 * 7) % 23 - 11)
        })
    }

    #[test]
    fn running_statistics_equal_the_statistics_of_all_samples() {
        let windows = [window(3), window(-40), window(250)];
        let log_energies = [0.8f32, 0.9, 0.85];
        let mut statistics = empty();
        for (imu, log_energy) in windows.iter().zip(log_energies) {
            statistics.update(imu, log_energy);
        }
        for axis in 0..IMU_AXES {
            let values: Vec<f64> = windows.iter().flatten().map(|sample| f64::from(sample[axis])).collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / values.len() as f64;
            let (running_mean, running_scale) = statistics.mean_scale(axis);
            assert!((running_mean - mean).abs() < 1e-9);
            assert!((running_scale - variance.sqrt()).abs() < 1e-9);
        }
        let (mean, scale) = statistics.mean_scale(LOG_ENERGY);
        assert!((mean - 0.85).abs() < 1e-6);
        assert!((scale - (0.005f64 / 3.0).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn training_statistics_have_the_weight_of_the_prior_taps() {
        let mut statistics = Statistics::from_training(2.0);
        assert_eq!(statistics.count[0], 2.0 * IMU_LEN as f64);
        assert_eq!(statistics.count[LOG_ENERGY], 2.0);
        let (mean, scale) = statistics.mean_scale(2);
        assert!((mean - TRAINING_MEAN[2]).abs() < 1e-9);
        assert!((scale - TRAINING_VARIANCE[2].sqrt()).abs() < 1e-9);
        // Two taps at a constant level have the weight of the two prior taps: the mean moves half-way.
        let level = [[1000i16; IMU_AXES]; IMU_LEN];
        statistics.update(&level, 1.0);
        statistics.update(&level, 1.0);
        let (mean, _) = statistics.mean_scale(2);
        assert!((mean - (TRAINING_MEAN[2] + 1000.0) / 2.0).abs() < 1e-9);
    }

    #[test]
    fn an_empty_or_constant_channel_has_the_scale_one() {
        let mut statistics = empty();
        assert_eq!(statistics.mean_scale(0), (0.0, 1.0));
        statistics.update(&[[5; IMU_AXES]; IMU_LEN], 0.5);
        assert_eq!(statistics.mean_scale(0), (5.0, 1.0));
        assert_eq!(statistics.log_energy_input(0.75), 0.25);
    }

    #[test]
    fn the_microphone_input_has_no_mean_and_a_peak_of_one() {
        let mut window = [100i16; AUDIO_LEN];
        window[10] = 1100;
        let mut out = [0.0f32; AUDIO_LEN];
        let log_energy = audio_input(&window, &mut out);
        let mean = 100.0 + 1000.0 / AUDIO_LEN as f32;
        let peak = 1100.0 - mean;
        assert!((out[10] - 1.0).abs() < 1e-6);
        assert!((out[0] - (100.0 - mean) / peak).abs() < 1e-7);
        assert!((log_energy - (peak + 1.0).log10() / 4.5).abs() < 1e-6);
    }
}
