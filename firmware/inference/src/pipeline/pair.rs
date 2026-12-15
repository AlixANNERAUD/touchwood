//! Several boards classify one tap together: the message of a board, the match of the taps of the
//! boards, and the head of the model with time differences.
//!
//! Each board runs its own detection and its two encoders. A secondary board sends one `Message` for
//! each tap: its embedding and the onset on the shared clock (`shared.rs`). The main board matches
//! the messages to its own taps, computes the time differences, and runs the head.
//!
//! The message is a block of `MESSAGE_BYTES` bytes with a checksum. It does not depend on the
//! transport. Over USB serial, a board prints it as one text line, `pair ` and the block in base64,
//! and a program on the PC copies this line to the main board. A radio link can send the block as it
//! is.

use super::capture::Tap;
use super::inputs::{Statistics, PRIOR_TAPS};
use super::model::{
    output_quantisation, run_head, Classifier, Embedding, Error, Quantisation, AUDIO_EMBEDDING, BOARD_INPUTS,
    IMU_EMBEDDING, SELF_TEST_BYTES,
};
use super::shared::difference_ms;
use super::trained_pair::{BOARDS, TIME_MEAN, TIME_VARIANCE, TRAINING_MEAN, TRAINING_VARIANCE};
use super::ZONES;
use nanoglia::{Allocator, ExecutionContext};

/// Bytes of one message.
pub const MESSAGE_BYTES: usize = 64;
const VERSION: u8 = 1;
/// Prefix of the text line that holds a message.
pub const LINE_PREFIX: &[u8] = b"pair ";
/// Characters of a message in base64.
const BASE64_CHARS: usize = MESSAGE_BYTES.div_ceil(3) * 4;
/// Longest text line with a message, without the end of line.
pub const LINE_BYTES: usize = LINE_PREFIX.len() + BASE64_CHARS;
/// Two taps of two boards are the same tap if their shared onsets are this close, in milliseconds
/// (`ALIGN_TOLERANCE_MS` of `touchwood.sync`).
pub const MATCH_TOLERANCE_MS: f64 = 20.0;
/// A tap waits this long for the tap of the other board, in microseconds. It is shorter than the
/// period of the shared time (2048 ms), so a time modulo this period is not ambiguous.
pub const MATCH_TIMEOUT_US: u64 = 1_000_000;
/// Taps of each board that wait for a match.
const PENDING: usize = 4;
/// Inputs of the head: the inputs of each board, then the time differences to the first board.
pub const PAIR_HEAD_INPUTS: usize = BOARDS * BOARD_INPUTS + BOARDS - 1;

/// What a board sends for one tap.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Message {
    /// Index of the board in the board order of the model.
    pub board: u8,
    /// Number of the message of this board, from 0. A gap shows a lost message.
    pub counter: u16,
    /// Onset on the shared clock (`shared::fixed_time`).
    pub onset: u32,
    /// High-pass level of the tap above the noise floor, in dB (0 to 255).
    pub level_db: u8,
    pub embedding: Embedding,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MessageError {
    Length,
    Checksum,
    Version,
    Board,
}

/// CRC-16/CCITT-FALSE (polynomial 0x1021, start 0xFFFF).
fn crc16(bytes: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &byte in bytes {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
        }
    }
    crc
}

impl Message {
    /// Little-endian layout: version (1), board (1), counter (2), onset (4), log-energy as `f32` (4),
    /// level (1), reserved (1), microphone embedding (32), IMU embedding (16), CRC-16 of the bytes
    /// before it (2).
    pub fn encode(&self) -> [u8; MESSAGE_BYTES] {
        let mut bytes = [0u8; MESSAGE_BYTES];
        bytes[0] = VERSION;
        bytes[1] = self.board;
        bytes[2..4].copy_from_slice(&self.counter.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.onset.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.embedding.log_energy.to_le_bytes());
        bytes[12] = self.level_db;
        for (byte, &step) in bytes[14..14 + AUDIO_EMBEDDING].iter_mut().zip(&self.embedding.audio) {
            *byte = step as u8;
        }
        let imu = 14 + AUDIO_EMBEDDING;
        for (byte, &step) in bytes[imu..imu + IMU_EMBEDDING].iter_mut().zip(&self.embedding.imu) {
            *byte = step as u8;
        }
        let crc = crc16(&bytes[..MESSAGE_BYTES - 2]);
        bytes[MESSAGE_BYTES - 2..].copy_from_slice(&crc.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, MessageError> {
        if bytes.len() != MESSAGE_BYTES {
            return Err(MessageError::Length);
        }
        let crc = u16::from_le_bytes([bytes[MESSAGE_BYTES - 2], bytes[MESSAGE_BYTES - 1]]);
        if crc != crc16(&bytes[..MESSAGE_BYTES - 2]) {
            return Err(MessageError::Checksum);
        }
        if bytes[0] != VERSION {
            return Err(MessageError::Version);
        }
        if usize::from(bytes[1]) >= BOARDS {
            return Err(MessageError::Board);
        }
        let imu = 14 + AUDIO_EMBEDDING;
        Ok(Self {
            board: bytes[1],
            counter: u16::from_le_bytes([bytes[2], bytes[3]]),
            onset: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            level_db: bytes[12],
            embedding: Embedding {
                audio: core::array::from_fn(|index| bytes[14 + index] as i8),
                imu: core::array::from_fn(|index| bytes[imu + index] as i8),
                log_energy: f32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
            },
        })
    }

    /// The text line of the message, without an end of line: `pair ` and the base64 of the block.
    pub fn line(&self) -> [u8; LINE_BYTES] {
        const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let bytes = self.encode();
        let mut line = [b'='; LINE_BYTES];
        line[..LINE_PREFIX.len()].copy_from_slice(LINE_PREFIX);
        for (group, chunk) in bytes.chunks(3).enumerate() {
            let value = chunk.iter().enumerate().fold(0u32, |value, (index, &byte)| value | u32::from(byte) << (16 - 8 * index));
            let out = &mut line[LINE_PREFIX.len() + 4 * group..];
            for index in 0..=chunk.len() {
                out[index] = ALPHABET[(value >> (18 - 6 * index)) as usize & 63];
            }
        }
        line
    }

    /// The message of a text line. `None` if the line is not a message line. Spaces and line ends
    /// after the base64 text are ignored.
    pub fn from_line(line: &[u8]) -> Option<Result<Self, MessageError>> {
        let text = line.strip_prefix(LINE_PREFIX)?;
        let mut bytes = [0u8; MESSAGE_BYTES + 2];
        let (mut count, mut bits, mut value) = (0usize, 0u32, 0u32);
        for &character in text {
            let digit = match character {
                b'A'..=b'Z' => character - b'A',
                b'a'..=b'z' => character - b'a' + 26,
                b'0'..=b'9' => character - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                b'=' | b'\r' | b'\n' | b' ' => continue,
                _ => return Some(Err(MessageError::Length)),
            };
            value = value << 6 | u32::from(digit);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                if count == bytes.len() {
                    return Some(Err(MessageError::Length));
                }
                bytes[count] = (value >> bits) as u8;
                count += 1;
            }
        }
        Some(Self::decode(&bytes[..count]))
    }
}

/// Collects the bytes of a serial port into lines.
pub struct LineBuffer {
    bytes: [u8; LINE_BYTES + 8],
    len: usize,
    /// The current line is longer than a message line: ignore it to its end.
    overflow: bool,
}

impl LineBuffer {
    pub const fn new() -> Self {
        Self {
            bytes: [0; LINE_BYTES + 8],
            len: 0,
            overflow: false,
        }
    }

    /// Add one byte. Returns the message at the end of a message line.
    pub fn push(&mut self, byte: u8) -> Option<Result<Message, MessageError>> {
        if byte == b'\n' {
            let result = if self.overflow { None } else { Message::from_line(&self.bytes[..self.len]) };
            self.len = 0;
            self.overflow = false;
            return result;
        }
        if self.len == self.bytes.len() {
            self.overflow = true;
        } else {
            self.bytes[self.len] = byte;
            self.len += 1;
        }
        None
    }
}

/// A tap of the main board that waits for the other boards.
#[derive(Clone, Copy)]
pub struct OwnTap {
    /// Onset on the shared clock.
    pub onset: u32,
    /// Onset as an index in the microphone stream of the main board, for the double-tap fusion.
    pub onset_sample: f64,
    pub level_db: f32,
    pub embedding: Embedding,
}

/// Result of the match of the taps of the boards.
#[derive(Clone, Copy)]
pub enum Matched {
    /// Every board heard the tap. `messages[k]` is the message of board `k`, `None` for the main board.
    /// `differences_ms[k - 1]` is the onset of board `k` minus the onset of board 0, in milliseconds.
    Tap {
        own: OwnTap,
        messages: [Option<Message>; BOARDS],
        differences_ms: [f64; BOARDS - 1],
    },
    /// Only the main board heard the tap in time.
    OwnOnly(OwnTap),
    /// Only this other board heard the tap in time.
    RemoteOnly(Message),
}

/// Matches the taps of the main board to the messages of the other boards.
pub struct Matcher {
    /// Index of the main board in the board order of the model.
    main: usize,
    own: [Option<(OwnTap, u64)>; PENDING],
    remote: [Option<(Message, u64)>; PENDING],
}

impl Matcher {
    pub const fn new(main: usize) -> Self {
        Self {
            main,
            own: [None; PENDING],
            remote: [None; PENDING],
        }
    }

    /// Put an entry into a free slot, or over the oldest entry.
    fn store<T: Copy>(slots: &mut [Option<(T, u64)>; PENDING], entry: T, now_us: u64) {
        let slot = match slots.iter().position(Option::is_none) {
            Some(free) => free,
            None => (0..PENDING).min_by_key(|&index| slots[index].map_or(0, |(_, time)| time)).unwrap_or(0),
        };
        slots[slot] = Some((entry, now_us));
    }

    /// Add a tap of the main board. `now_us` is a local time in microseconds.
    pub fn push_own(&mut self, tap: OwnTap, now_us: u64) {
        Self::store(&mut self.own, tap, now_us);
    }

    /// Add a message of another board. A message of the main board itself is ignored.
    pub fn push_remote(&mut self, message: Message, now_us: u64) {
        if usize::from(message.board) != self.main {
            Self::store(&mut self.remote, message, now_us);
        }
    }

    /// The next result, if there is one. Call it until it returns `None`.
    pub fn poll(&mut self, now_us: u64) -> Option<Matched> {
        for own_slot in 0..PENDING {
            let Some((own, _)) = self.own[own_slot] else {
                continue;
            };
            // One message of each other board with the onset of this tap.
            let mut messages: [Option<Message>; BOARDS] = [None; BOARDS];
            let mut slots = [usize::MAX; BOARDS];
            for (slot, entry) in self.remote.iter().enumerate() {
                let Some((message, _)) = entry else {
                    continue;
                };
                let board = usize::from(message.board);
                let distance = libm::fabs(difference_ms(message.onset, own.onset));
                let closer = messages[board]
                    .map_or(true, |kept| distance < libm::fabs(difference_ms(kept.onset, own.onset)));
                if distance <= MATCH_TOLERANCE_MS && closer {
                    messages[board] = Some(*message);
                    slots[board] = slot;
                }
            }
            if (0..BOARDS).all(|board| board == self.main || messages[board].is_some()) {
                let onset = |board: usize| messages[board].map_or(own.onset, |message| message.onset);
                let first = onset(0);
                self.own[own_slot] = None;
                for slot in slots {
                    if slot != usize::MAX {
                        self.remote[slot] = None;
                    }
                }
                return Some(Matched::Tap {
                    own,
                    messages,
                    differences_ms: core::array::from_fn(|index| difference_ms(onset(index + 1), first)),
                });
            }
        }
        for entry in self.own.iter_mut() {
            if entry.is_some_and(|(_, time)| now_us.saturating_sub(time) > MATCH_TIMEOUT_US) {
                return entry.take().map(|(tap, _)| Matched::OwnOnly(tap));
            }
        }
        for entry in self.remote.iter_mut() {
            if entry.is_some_and(|(_, time)| now_us.saturating_sub(time) > MATCH_TIMEOUT_US) {
                return entry.take().map(|(message, _)| Matched::RemoteOnly(message));
            }
        }
        None
    }
}

/// Running count, mean and sum of squared deviations of each time difference, as the channels of
/// `inputs::Statistics`. They start from the statistics of the training taps.
#[derive(Clone, Copy)]
pub struct TimeStatistics {
    pub count: f64,
    pub mean: [f64; BOARDS - 1],
    pub m2: [f64; BOARDS - 1],
}

impl TimeStatistics {
    /// The statistics of the training taps with the weight of `taps` taps.
    pub fn from_training(taps: f64) -> Self {
        Self {
            count: taps,
            mean: TIME_MEAN,
            m2: TIME_VARIANCE.map(|variance| variance * taps),
        }
    }

    /// Standardised time difference `index`, as the host computes it: in float64, then float32.
    pub fn input(&self, index: usize, difference_ms: f64) -> f32 {
        let variance = self.m2[index] / self.count.max(1.0);
        let mean = self.mean[index];
        let constant = self.count == 0.0 || variance <= 1e-12 * (mean * mean).max(1.0);
        let scale = if constant { 1.0 } else { libm::sqrt(variance) };
        ((difference_ms - mean) / scale) as f32
    }

    /// Add the time differences of one tap.
    pub fn update(&mut self, differences_ms: &[f64; BOARDS - 1]) {
        let total = self.count + 1.0;
        for (index, &difference) in differences_ms.iter().enumerate() {
            let delta = difference - self.mean[index];
            self.m2[index] += delta * delta * self.count / total;
            self.mean[index] += delta / total;
        }
        self.count = total;
    }
}

impl Default for TimeStatistics {
    fn default() -> Self {
        Self::from_training(PRIOR_TAPS)
    }
}

/// Head of the model with time differences, on the main board.
pub struct PairHead {
    pub time: TimeStatistics,
    inputs: [f32; PAIR_HEAD_INPUTS],
}

impl PairHead {
    pub fn new(time: TimeStatistics) -> Self {
        Self {
            time,
            inputs: [0.0; PAIR_HEAD_INPUTS],
        }
    }

    /// The head inputs of the latest tap. Only `host/inference-check` reads them.
    #[allow(dead_code)]
    pub fn inputs(&self) -> &[f32] {
        &self.inputs
    }

    /// Int8 output of the head for one tap: `embeddings[k]` is the embedding of board `k`. The time
    /// differences then update their statistics, if `adapt` is true.
    pub fn classify<A: Allocator, B: Allocator>(
        &mut self,
        embeddings: &[Embedding; BOARDS],
        differences_ms: &[f64; BOARDS - 1],
        audio: Quantisation,
        imu: Quantisation,
        head: &mut ExecutionContext<'_, '_, A, B>,
        adapt: bool,
    ) -> Result<[i8; ZONES], Error> {
        for (board, embedding) in embeddings.iter().enumerate() {
            embedding.head_inputs(audio, imu, &mut self.inputs[board * BOARD_INPUTS..(board + 1) * BOARD_INPUTS]);
        }
        for (index, &difference) in differences_ms.iter().enumerate() {
            self.inputs[BOARDS * BOARD_INPUTS + index] = self.time.input(index, difference);
        }
        let steps = run_head(head, &self.inputs)?;
        if adapt {
            self.time.update(differences_ms);
        }
        Ok(steps)
    }
}

/// The statistics of the training taps of one board with the weight of `taps` taps.
pub fn training_statistics(board: usize, taps: f64) -> Statistics {
    Statistics::from_prior(&TRAINING_MEAN[board], &TRAINING_VARIANCE[board], taps)
}

/// Bytes of the stored self-test of a secondary board: the windows of one training tap, then the
/// message block that the board must give for it (`scripts/pair_parity.py` writes it from the encoder
/// outputs of the LiteRT builtin kernels).
pub const SELF_TEST_SECONDARY_BYTES: usize = SELF_TEST_BYTES + MESSAGE_BYTES;
/// Bytes of the stored self-test of the main board: its windows of one training tap, the message
/// blocks of the other boards in board order, the time differences in milliseconds (`f64`), then the
/// int8 output of the head on the LiteRT builtin kernels.
pub const SELF_TEST_MAIN_BYTES: usize = SELF_TEST_BYTES + (BOARDS - 1) * (MESSAGE_BYTES + 8) + ZONES;

/// Self-test of a secondary board: its two encoders must give the int8 embedding of the stored message.
/// The log-energy is a float value: it must be within 0.0001 of the stored one. The running statistics
/// do not change. `tap` is working memory for the windows.
pub fn self_test_secondary<A: Allocator, B: Allocator>(
    board: usize,
    classifier: &mut Classifier,
    tap: &mut Tap,
    stored: &[u8; SELF_TEST_SECONDARY_BYTES],
    audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
    imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
) -> Result<bool, Error> {
    let (windows, expected) = stored.split_at(SELF_TEST_BYTES);
    let Ok(expected) = Message::decode(expected) else {
        return Ok(false);
    };
    let windows: &[u8; SELF_TEST_BYTES] = windows.try_into().unwrap_or(&[0; SELF_TEST_BYTES]);
    let embedding =
        classifier.stored_embedding(tap, windows, training_statistics(board, 1.0), audio_encoder, imu_encoder)?;
    Ok(embedding.audio == expected.embedding.audio
        && embedding.imu == expected.embedding.imu
        && libm::fabsf(embedding.log_energy - expected.embedding.log_energy) < 1e-4)
}

/// Self-test of the main board `main`: its two encoders on its stored windows, the stored messages of
/// the other boards and the stored time differences must give the stored int8 output of the head. The
/// running statistics do not change. `tap` is working memory for the windows.
pub fn self_test_main<A: Allocator, B: Allocator>(
    main: usize,
    classifier: &mut Classifier,
    tap: &mut Tap,
    stored: &[u8; SELF_TEST_MAIN_BYTES],
    audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
    imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
    head: &mut ExecutionContext<'_, '_, A, B>,
) -> Result<bool, Error> {
    let (windows, rest) = stored.split_at(SELF_TEST_BYTES);
    let (messages, rest) = rest.split_at((BOARDS - 1) * MESSAGE_BYTES);
    let (times, expected) = rest.split_at((BOARDS - 1) * 8);
    let windows: &[u8; SELF_TEST_BYTES] = windows.try_into().unwrap_or(&[0; SELF_TEST_BYTES]);
    let own =
        classifier.stored_embedding(tap, windows, training_statistics(main, 1.0), audio_encoder, imu_encoder)?;
    let mut embeddings = [own; BOARDS];
    for block in messages.chunks(MESSAGE_BYTES) {
        match Message::decode(block) {
            Ok(message) if usize::from(message.board) != main => {
                embeddings[usize::from(message.board)] = message.embedding;
            }
            _ => return Ok(false),
        }
    }
    let differences: [f64; BOARDS - 1] = core::array::from_fn(|index| {
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&times[8 * index..8 * index + 8]);
        f64::from_le_bytes(bytes)
    });
    let steps = PairHead::new(TimeStatistics::from_training(1.0)).classify(
        &embeddings,
        &differences,
        output_quantisation(audio_encoder)?,
        output_quantisation(imu_encoder)?,
        head,
        false,
    )?;
    Ok(steps.iter().zip(expected).all(|(&step, &byte)| step == byte as i8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::shared::fixed_time;

    fn embedding(seed: i8) -> Embedding {
        Embedding {
            audio: core::array::from_fn(|index| seed.wrapping_mul(7).wrapping_add(index as i8 * 5)),
            imu: core::array::from_fn(|index| seed.wrapping_sub(index as i8 * 11)),
            log_energy: f32::from(seed) * 0.125 - 0.3,
        }
    }

    fn message(board: u8, counter: u16, onset_ms: f64) -> Message {
        Message {
            board,
            counter,
            onset: fixed_time(onset_ms),
            level_db: 52,
            embedding: embedding(counter as i8),
        }
    }

    fn own(onset_ms: f64) -> OwnTap {
        OwnTap {
            onset: fixed_time(onset_ms),
            onset_sample: onset_ms * 16.0,
            level_db: 50.0,
            embedding: embedding(-3),
        }
    }

    #[test]
    fn a_message_survives_the_block_and_the_text_line() {
        let sent = message(0, 0xBEEF, 2047.999);
        assert_eq!(Message::decode(&sent.encode()), Ok(sent));
        let line = sent.line();
        assert_eq!(line.len(), 93);
        assert!(line.starts_with(b"pair "));
        assert!(line.iter().all(|byte| byte.is_ascii_graphic() || *byte == b' '));
        assert_eq!(Message::from_line(&line), Some(Ok(sent)));
        let mut with_end = line.to_vec();
        with_end.extend_from_slice(b"\r");
        assert_eq!(Message::from_line(&with_end), Some(Ok(sent)));
        assert_eq!(Message::from_line(b"status selftest=ok"), None);
    }

    #[test]
    fn a_damaged_message_is_refused() {
        let mut bytes = message(0, 7, 10.0).encode();
        bytes[20] ^= 1;
        assert_eq!(Message::decode(&bytes), Err(MessageError::Checksum));
        assert_eq!(Message::decode(&bytes[..40]), Err(MessageError::Length));
        let mut line = message(0, 7, 10.0).line();
        line[30] = if line[30] == b'A' { b'B' } else { b'A' };
        assert_eq!(Message::from_line(&line), Some(Err(MessageError::Checksum)));
        assert_eq!(Message::from_line(&line[..50]), Some(Err(MessageError::Length)));
        let unknown_board = Message { board: BOARDS as u8, ..message(0, 7, 10.0) };
        assert_eq!(Message::decode(&unknown_board.encode()), Err(MessageError::Board));
    }

    #[test]
    fn the_line_buffer_finds_the_message_lines() {
        let sent = message(0, 3, 500.25);
        let mut stream = b"status floor=1.0dB\r\n".to_vec();
        stream.extend_from_slice(&sent.line());
        stream.extend_from_slice(b"\r\n");
        stream.extend_from_slice(&[b'x'; 300]);
        stream.extend_from_slice(b"\n");
        stream.extend_from_slice(&sent.line());
        stream.extend_from_slice(b"\n");
        let mut buffer = LineBuffer::new();
        let found: Vec<_> = stream.iter().filter_map(|&byte| buffer.push(byte)).collect();
        assert_eq!(found, vec![Ok(sent), Ok(sent)]);
    }

    #[test]
    fn taps_with_near_onsets_match_in_any_order_of_arrival() {
        // The main board is board 1. The time difference is its onset minus the onset of board 0.
        let mut matcher = Matcher::new(1);
        matcher.push_remote(message(0, 0, 2047.5), 0);
        assert!(matcher.poll(1000).is_none());
        matcher.push_own(own(1.75), 200_000);
        let Some(Matched::Tap { differences_ms, messages, .. }) = matcher.poll(200_000) else {
            panic!("no match");
        };
        assert!((differences_ms[0] - 2.25).abs() < 1e-4);
        assert_eq!(messages[0].map(|message| message.counter), Some(0));
        assert!(messages[1].is_none());
        assert!(matcher.poll(5_000_000).is_none());

        // The two taps of a double tap, 300 ms apart: each message goes to its own tap.
        matcher.push_own(own(100.0), 0);
        matcher.push_own(own(400.0), 0);
        matcher.push_remote(message(0, 2, 401.0), 0);
        matcher.push_remote(message(0, 1, 99.0), 0);
        let mut found = [0u16; 2];
        for slot in found.iter_mut() {
            let Some(Matched::Tap { messages, differences_ms, .. }) = matcher.poll(0) else {
                panic!("no match");
            };
            *slot = messages[0].unwrap().counter;
            assert!((differences_ms[0].abs() - 1.0).abs() < 1e-4);
        }
        assert_eq!(found, [1, 2]);
    }

    #[test]
    fn a_tap_of_one_board_alone_is_reported_after_the_timeout() {
        let mut matcher = Matcher::new(1);
        matcher.push_own(own(100.0), 0);
        matcher.push_remote(message(0, 5, 150.0), 10_000);
        // 50 ms apart: not the same tap.
        assert!(matcher.poll(MATCH_TIMEOUT_US).is_none());
        assert!(matches!(matcher.poll(MATCH_TIMEOUT_US + 1), Some(Matched::OwnOnly(_))));
        assert!(matcher.poll(MATCH_TIMEOUT_US + 1).is_none());
        assert!(matches!(matcher.poll(MATCH_TIMEOUT_US + 10_001), Some(Matched::RemoteOnly(message)) if message.counter == 5));
        // A message of the main board itself is ignored.
        matcher.push_remote(message(1, 6, 150.0), 0);
        assert!(matcher.poll(10 * MATCH_TIMEOUT_US).is_none());
    }

    #[test]
    fn time_statistics_follow_the_taps() {
        let mut statistics = TimeStatistics { count: 0.0, mean: [0.0], m2: [0.0] };
        assert_eq!(statistics.input(0, 1.5), 1.5);
        for difference in [1.0, 2.0, 3.0, 6.0] {
            statistics.update(&[difference]);
        }
        assert!((statistics.mean[0] - 3.0).abs() < 1e-12);
        assert!((statistics.m2[0] - 14.0).abs() < 1e-12);
        let expected = (4.0 - 3.0) / (14.0f64 / 4.0).sqrt();
        assert!((f64::from(statistics.input(0, 4.0)) - expected).abs() < 1e-6);
        let training = TimeStatistics::from_training(8.0);
        assert_eq!(training.input(0, TIME_MEAN[0]), 0.0);
    }
}
