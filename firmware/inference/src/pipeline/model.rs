//! Runs the three int8 parts of the model: the microphone encoder, the IMU encoder and the head.
//!
//! Each part takes float values and quantises them to its int8 input. The float values of an int8
//! output follow the arithmetic of `touchwood.export.TFLiteModel`: float32, and rounding of ties to
//! even. The encoders give an `Embedding` with their int8 outputs, which a board can send to another
//! board: the head input gets the float values of these outputs.

use super::capture::{ImuSample, Tap};
use super::inputs::{audio_input, Statistics};
use super::{AUDIO_LEN, IMU_AXES, IMU_LEN, ZONES};
use nanoglia::{Allocator, ExecutionContext};

/// Outputs of the microphone encoder.
pub const AUDIO_EMBEDDING: usize = 32;
/// Outputs of the IMU encoder.
pub const IMU_EMBEDDING: usize = 16;
/// Inputs of the head for one board: the microphone embedding, the log-energy, then the IMU embedding.
pub const BOARD_INPUTS: usize = AUDIO_EMBEDDING + 1 + IMU_EMBEDDING;
/// Inputs of the head of the single-board model.
pub const HEAD_INPUTS: usize = BOARD_INPUTS;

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

/// Scale and zero point of an int8 tensor.
#[derive(Clone, Copy)]
pub struct Quantisation {
    pub scale: f32,
    pub zero_point: f32,
}

impl Quantisation {
    /// Float value of an int8 value.
    pub fn value(&self, step: i8) -> f32 {
        (f32::from(step) - self.zero_point) * self.scale
    }
}

/// Quantisation of the output of a part.
pub fn output_quantisation<A: Allocator, B: Allocator>(
    context: &ExecutionContext<'_, '_, A, B>,
) -> Result<Quantisation, Error> {
    let quantisation = context.output(0)?.quantization();
    Ok(Quantisation {
        scale: quantisation.scale(),
        zero_point: quantisation.zero_point() as f32,
    })
}

/// Run one part on float values and copy its int8 output.
pub fn run_part<A: Allocator, B: Allocator>(
    name: &'static str,
    context: &mut ExecutionContext<'_, '_, A, B>,
    input: &[f32],
    output: &mut [i8],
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
    let values = context.output(0)?.as_slice::<i8>()?;
    if values.len() != output.len() {
        return Err(Error::Shape(name));
    }
    output.copy_from_slice(values);
    Ok(())
}

/// What the encoders of one board give for one tap.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Embedding {
    /// Int8 output of the microphone encoder.
    pub audio: [i8; AUDIO_EMBEDDING],
    /// Int8 output of the IMU encoder.
    pub imu: [i8; IMU_EMBEDDING],
    /// Standardised log-energy of the microphone window.
    pub log_energy: f32,
}

impl Embedding {
    /// Write the head inputs of this board: the float values of the two encoder outputs, with the
    /// log-energy between them.
    pub fn head_inputs(&self, audio: Quantisation, imu: Quantisation, out: &mut [f32]) {
        for (value, &step) in out[..AUDIO_EMBEDDING].iter_mut().zip(&self.audio) {
            *value = audio.value(step);
        }
        out[AUDIO_EMBEDDING] = self.log_energy;
        for (value, &step) in out[AUDIO_EMBEDDING + 1..BOARD_INPUTS].iter_mut().zip(&self.imu) {
            *value = imu.value(step);
        }
    }
}

/// Run the head on float inputs. Returns its int8 output.
pub fn run_head<A: Allocator, B: Allocator>(
    head: &mut ExecutionContext<'_, '_, A, B>,
    inputs: &[f32],
) -> Result<[i8; ZONES], Error> {
    let mut steps = [0i8; ZONES];
    run_part("head", head, inputs, &mut steps)?;
    Ok(steps)
}

/// Zone probabilities of the int8 output of the head, whose scale is 1/256 and zero point -128 (softmax).
pub fn probabilities<A: Allocator, B: Allocator>(
    head: &ExecutionContext<'_, '_, A, B>,
    steps: &[i8; ZONES],
) -> Result<[f32; ZONES], Error> {
    let quantisation = output_quantisation(head)?;
    Ok(steps.map(|step| quantisation.value(step)))
}

/// Read the stored windows of a self-test into a tap: the microphone window, then the IMU window, as
/// little-endian `i16`.
pub fn stored_tap(windows: &[u8], tap: &mut Tap) {
    let value = |index: usize| i16::from_le_bytes([windows[2 * index], windows[2 * index + 1]]);
    for (index, sample) in tap.audio.iter_mut().enumerate() {
        *sample = value(index);
    }
    for (index, sample) in tap.imu.iter_mut().enumerate() {
        let row: ImuSample = core::array::from_fn(|axis| value(AUDIO_LEN + index * IMU_AXES + axis));
        *sample = row;
    }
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
    /// The test uses `training`, the statistics of the training taps, and does not change the running
    /// statistics. It checks the three parts, the kernels of the target and the input computation.
    /// `tap` is working memory for the windows.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn self_test<A: Allocator, B: Allocator>(
        &mut self,
        tap: &mut Tap,
        windows: &[u8; SELF_TEST_BYTES],
        expected: &[i8; ZONES],
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
    ) -> Result<bool, Error> {
        stored_tap(windows, tap);
        let running = self.statistics;
        // Any weight gives the mean and the scale of the training taps.
        self.statistics = Statistics::from_training(1.0);
        let result = self.classify_steps(tap, audio_encoder, imu_encoder, head, false);
        self.statistics = running;
        Ok(result? == *expected)
    }

    /// The embedding of the stored tap of `windows` with the statistics `training`. The running
    /// statistics do not change. `tap` is working memory for the windows.
    #[allow(dead_code)]
    pub fn stored_embedding<A: Allocator, B: Allocator>(
        &mut self,
        tap: &mut Tap,
        windows: &[u8; SELF_TEST_BYTES],
        training: Statistics,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
    ) -> Result<Embedding, Error> {
        stored_tap(windows, tap);
        let running = self.statistics;
        self.statistics = training;
        let result = self.encode(tap, audio_encoder, imu_encoder, false);
        self.statistics = running;
        result
    }

    /// Run the two encoders on one tap. The tap then updates the statistics, if `adapt` is true.
    pub fn encode<A: Allocator, B: Allocator>(
        &mut self,
        tap: &Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        adapt: bool,
    ) -> Result<Embedding, Error> {
        let log_energy = audio_input(&tap.audio, &mut self.audio);
        self.statistics.imu_input(&tap.imu, &mut self.imu);
        let mut embedding = Embedding {
            audio: [0; AUDIO_EMBEDDING],
            imu: [0; IMU_EMBEDDING],
            log_energy: self.statistics.log_energy_input(log_energy),
        };
        run_part("audio_encoder", audio_encoder, &self.audio, &mut embedding.audio)?;
        run_part("imu_encoder", imu_encoder, &self.imu, &mut embedding.imu)?;
        if adapt {
            self.statistics.update(&tap.imu, log_energy);
        }
        Ok(embedding)
    }

    /// Int8 output of the head of the single-board model for one tap.
    fn classify_steps<A: Allocator, B: Allocator>(
        &mut self,
        tap: &Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
        adapt: bool,
    ) -> Result<[i8; ZONES], Error> {
        let embedding = self.encode(tap, audio_encoder, imu_encoder, adapt)?;
        embedding.head_inputs(
            output_quantisation(audio_encoder)?,
            output_quantisation(imu_encoder)?,
            &mut self.head,
        );
        run_head(head, &self.head)
    }

    /// Zone probabilities of one tap with the single-board model. The tap then updates the statistics,
    /// if `adapt` is true.
    #[allow(dead_code)]
    pub fn classify<A: Allocator, B: Allocator>(
        &mut self,
        tap: &Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
        adapt: bool,
    ) -> Result<[f32; ZONES], Error> {
        let steps = self.classify_steps(tap, audio_encoder, imu_encoder, head, adapt)?;
        probabilities(head, &steps)
    }
}
