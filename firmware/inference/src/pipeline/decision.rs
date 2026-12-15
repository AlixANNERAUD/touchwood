//! Decision for each tap, with the fusion of the two taps of a double tap.
//!
//! A tap that starts less than `DOUBLE_TAP_SAMPLES` after the previous tap is its second tap: the
//! decision uses the mean of the probabilities of the two taps, as the double-tap evaluation of the
//! sweep does. A third tap starts a new decision.

use super::{AUDIO_RATE, ZONES};

/// Longest time between the two taps of a double tap, in microphone samples (0.6 s).
pub const DOUBLE_TAP_SAMPLES: f64 = 0.6 * AUDIO_RATE as f64;

#[derive(Clone, Copy)]
pub struct Decision {
    pub zone: usize,
    /// Probability of the zone, from the fused probabilities for a double tap.
    pub confidence: f32,
    /// True if this tap is the second tap of a double tap.
    pub double: bool,
}

pub struct Fusion {
    previous: Option<(f64, [f32; ZONES])>,
}

impl Fusion {
    pub const fn new() -> Self {
        Self { previous: None }
    }

    /// Decide for a tap with the given onset (index in the microphone stream) and zone probabilities.
    pub fn decide(&mut self, onset: f64, probabilities: &[f32; ZONES]) -> Decision {
        let mut fused = *probabilities;
        let mut double = false;
        match self.previous.take() {
            Some((previous_onset, previous)) if onset - previous_onset < DOUBLE_TAP_SAMPLES => {
                for (value, earlier) in fused.iter_mut().zip(previous) {
                    *value = (*value + earlier) / 2.0;
                }
                double = true;
            }
            _ => self.previous = Some((onset, *probabilities)),
        }
        let mut zone = 0;
        for index in 1..ZONES {
            if fused[index] > fused[zone] {
                zone = index;
            }
        }
        Decision {
            zone,
            confidence: fused[zone],
            double,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_hot(zone: usize, probability: f32) -> [f32; ZONES] {
        let mut probabilities = [(1.0 - probability) / (ZONES - 1) as f32; ZONES];
        probabilities[zone] = probability;
        probabilities
    }

    #[test]
    fn the_second_tap_uses_the_mean_of_the_two_taps() {
        let mut fusion = Fusion::new();
        let first = fusion.decide(16_000.0, &one_hot(2, 0.9));
        assert!(!first.double);
        assert_eq!(first.zone, 2);
        // The second tap alone gives zone 5, the mean of the two taps gives zone 2.
        let second = fusion.decide(16_000.0 + 0.4 * 16_000.0, &one_hot(5, 0.6));
        assert!(second.double);
        assert_eq!(second.zone, 2);
        assert!((second.confidence - (0.9 + 0.4 / 7.0) / 2.0).abs() < 1e-6);
    }

    #[test]
    fn a_third_tap_and_a_late_tap_start_a_new_decision() {
        let mut fusion = Fusion::new();
        fusion.decide(0.0, &one_hot(1, 0.9));
        assert!(fusion.decide(5_000.0, &one_hot(1, 0.9)).double);
        let third = fusion.decide(10_000.0, &one_hot(3, 0.7));
        assert!(!third.double);
        assert_eq!(third.zone, 3);
        let late = fusion.decide(10_000.0 + DOUBLE_TAP_SAMPLES, &one_hot(4, 0.7));
        assert!(!late.double);
        assert_eq!(late.zone, 4);
    }
}
