//! Tap pipeline of the single-board firmware: detection, windows, model inputs and decision.
//!
//! This module uses no hardware and no allocator. The firmware compiles it for the board, and
//! `host/inference-check` compiles the same files for the PC, to replay recorded takes.
//!
//! The values must equal the inputs of the training (`host/scripts/train_single_board.py`):
//!
//! - `capture`: finds a tap in the microphone stream and cuts the microphone and IMU windows, as
//!   `touchwood.dataset.load_recordings` does for a labelled take;
//! - `inputs`: converts the windows to the model inputs, as `touchwood.features.prepare` does, and
//!   standardises the IMU window and the log-energy with running statistics;
//! - `model`: runs one int8 part of the model on float values, as `touchwood.export.TFLiteModel` does;
//! - `decision`: fuses the two taps of a double tap;
//! - `shared`: converts an onset to the shared clock of several boards (USB start-of-frame);
//! - `pair`: the message of a board, the match of the taps of the boards, and the head of the model with
//!   time differences. `trained_pair` holds the statistics of that model, `trained` those of the
//!   single-board model.

pub mod capture;
pub mod decision;
pub mod detect;
pub mod inputs;
pub mod model;
pub mod pair;
pub mod shared;
pub mod trained;
pub mod trained_pair;

/// Microphone sample rate in Hz.
pub const AUDIO_RATE: u32 = 16_000;
/// Samples of the microphone window (50 ms).
pub const AUDIO_LEN: usize = 800;
/// Samples of the microphone window before the onset (5 ms).
pub const AUDIO_PRE: usize = 80;
/// Samples of the IMU window (about 100 ms).
pub const IMU_LEN: usize = 100;
/// Samples of the IMU window before the onset.
pub const IMU_PRE: i64 = 4;
/// Axes of one IMU sample: accelerometer X, Y, Z, then gyroscope X, Y, Z.
pub const IMU_AXES: usize = 6;
/// Nominal IMU sample rate in Hz. The real rate is measured from the timestamps.
pub const IMU_RATE: f64 = 952.0;
/// Zones of the 4 x 2 grid, numbered row by row.
pub const ZONES: usize = 8;
/// Columns of the zone grid.
pub const ZONE_COLUMNS: usize = 4;
