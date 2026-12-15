//! Runs the three int8 parts of the model: the microphone encoder, the IMU encoder and the head.
//!
//! Each part takes float values, quantises them to its int8 input, and returns the float values of its
//! int8 output, with the arithmetic of `touchwood.export.TFLiteModel`: float32, and rounding of ties
//! to even.

use super::capture::{ImuSample, Tap};
use super::inputs::{audio_input, Statistics};
use super::{AUDIO_LEN, IMU_AXES, IMU_LEN, ZONES};
use nanoglia::{Allocator, ExecutionContext};

/// Outputs of the microphone encoder.
pub const AUDIO_EMBEDDING: usize = 32;
/// Outputs of the IMU encoder.
pub const IMU_EMBEDDING: usize = 16;
/// Inputs of the head: the microphone embedding, the log-energy, then the IMU embedding.
pub const HEAD_INPUTS: usize = AUDIO_EMBEDDING + 1 + IMU_EMBEDDING;

/// A part does not have the tensor sizes that the firmware expects.
#[derive(Clone, Copy, Debug)]
pub enum Error {
    Runtime(nanoglia::Error),
    /// The part with this name has another input or output size.
    Shape(&'static str),
}

impl From<nanoglia::Error> for Error {
    fn from(error: nanoglia::Error) -> Self {
        Self::Runtime(error)
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Runtime(error) => write!(formatter, "{error}"),
            Self::Shape(part) => write!(formatter, "{part}: unexpected tensor size"),
        }
    }
}

/// Bytes of the stored windows of the self-test: the microphone window, then the IMU window, as
/// little-endian `i16`.
pub const SELF_TEST_BYTES: usize = 2 * (AUDIO_LEN + IMU_LEN * IMU_AXES);

/// Int8 value of a probability of the head, whose output has the scale 1/256 and the zero point -128.
pub fn probability_step(probability: f32) -> i8 {
    (libm::rintf(probability * 256.0) - 128.0).clamp(-128.0, 127.0) as i8
}

/// Run one part on float values.
pub fn run_part<A: Allocator, B: Allocator>(
    name: &'static str,
    context: &mut ExecutionContext<'_, '_, A, B>,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), Error> {
    {
        // The input is written before every run: the memory plan can reuse its buffer.
        let mut tensor = context.input_mut(0)?;
        let quantisation = tensor.quantization();
        let (scale, zero_point) = (quantisation.scale(), quantisation.zero_point() as f32);
        let values = tensor.as_mut_slice::<i8>()?;
        if values.len() != input.len() {
            return Err(Error::Shape(name));
        }
        for (value, &x) in values.iter_mut().zip(input) {
            *value = libm::rintf(x / scale + zero_point).clamp(-128.0, 127.0) as i8;
        }
    }
    context.compute()?;
    let tensor = context.output(0)?;
    let quantisation = tensor.quantization();
    let (scale, zero_point) = (quantisation.scale(), quantisation.zero_point() as f32);
    let values = tensor.as_slice::<i8>()?;
    if values.len() != output.len() {
        return Err(Error::Shape(name));
    }
    for (y, &value) in output.iter_mut().zip(values) {
        *y = (f32::from(value) - zero_point) * scale;
    }
    Ok(())
}

/// Float buffers of one classification. They are too large for the stack of the firmware.
pub struct Classifier {
    pub statistics: Statistics,
    audio: [f32; AUDIO_LEN],
    imu: [f32; IMU_LEN * IMU_AXES],
    head: [f32; HEAD_INPUTS],
}

impl Classifier {
    pub fn new(statistics: Statistics) -> Self {
        Self {
            statistics,
            audio: [0.0; AUDIO_LEN],
            imu: [0.0; IMU_LEN * IMU_AXES],
            head: [0.0; HEAD_INPUTS],
        }
    }

    /// The model inputs of the latest tap: the microphone window, the IMU window, and the head inputs.
    /// Only `host/inference-check` reads them.
    #[allow(dead_code)]
    pub fn inputs(&self) -> (&[f32], &[f32], &[f32]) {
        (&self.audio, &self.imu, &self.head)
    }

    /// Classify the stored tap of `windows` and compare the int8 output of the head with `expected`,
    /// the output of the LiteRT builtin kernels on the PC (`scripts/inference_parity.py` writes both).
    ///
    /// The test uses the statistics of the training taps and does not change the running statistics.
    /// It checks the three parts, the kernels of the target and the input computation. `tap` is working
    /// memory for the windows.
    pub fn self_test<A: Allocator, B: Allocator>(
        &mut self,
        tap: &mut Tap,
        windows: &[u8; SELF_TEST_BYTES],
        expected: &[i8; ZONES],
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
    ) -> Result<bool, Error> {
        let value = |index: usize| i16::from_le_bytes([windows[2 * index], windows[2 * index + 1]]);
        for (index, sample) in tap.audio.iter_mut().enumerate() {
            *sample = value(index);
        }
        for (index, sample) in tap.imu.iter_mut().enumerate() {
            let row: ImuSample = core::array::from_fn(|axis| value(AUDIO_LEN + index * IMU_AXES + axis));
            *sample = row;
        }
        let running = self.statistics;
        // Any weight gives the mean and the scale of the training taps.
        self.statistics = Statistics::from_training(1.0);
        let result = self.classify(tap, audio_encoder, imu_encoder, head, false);
        self.statistics = running;
        let probabilities = result?;
        Ok(probabilities.iter().zip(expected).all(|(&probability, &step)| probability_step(probability) == step))
    }

    /// Zone probabilities of one tap. The tap then updates the statistics, if `adapt` is true.
    pub fn classify<A: Allocator, B: Allocator>(
        &mut self,
        tap: &Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
        adapt: bool,
    ) -> Result<[f32; ZONES], Error> {
        let log_energy = audio_input(&tap.audio, &mut self.audio);
        self.statistics.imu_input(&tap.imu, &mut self.imu);
        let (audio_embedding, rest) = self.head.split_at_mut(AUDIO_EMBEDDING);
        run_part("audio_encoder", audio_encoder, &self.audio, audio_embedding)?;
        rest[0] = self.statistics.log_energy_input(log_energy);
        run_part("imu_encoder", imu_encoder, &self.imu, &mut rest[1..])?;
        let mut probabilities = [0.0; ZONES];
        run_part("head", head, &self.head, &mut probabilities)?;
        if adapt {
            self.statistics.update(&tap.imu, log_energy);
        }
        Ok(probabilities)
    }
}
