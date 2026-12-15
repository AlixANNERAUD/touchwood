//! The modes `pair-windows` and `pair` of `inference-check`: the two-board firmware on the host.
//!
//! One process runs the pipeline of both boards. The secondary board (board 0 of the model) makes a
//! message for each of its taps. The message goes through its text line, as over USB serial, to the
//! matcher of the main board (board 1), which runs the head.
//!
//! `pair-windows MODELS WINDOWS.bin OUTPUT.bin`: `WINDOWS.bin` holds one record per tap: the windows
//! of board 0, the windows of board 1 (each 800 `i16` of the microphone, then 100 samples of 6 `i16` of
//! the IMU), then the time difference in milliseconds as `f64` (NaN: no shared time, the input is then
//! 0 as on the host). `OUTPUT.bin` gets one record per tap, all `f32`: the 99 head inputs and the 8 zone
//! probabilities. The statistics do not change between the taps.
//!
//! `pair MODELS STREAM.bin...`: each `STREAM.bin` is one take of the two boards, a sequence of records
//! in the order of their arrival on the PC: kind (`u8`: 1 = microphone, 2 = IMU, 3 = hardware times
//! of the next microphone block of the board), board (`u8`), arrival time in microseconds (`u64`),
//! board timestamp in microseconds (`u32`), count (`u16`), then the payload. The payload of kind 3 is
//! the timer ticks of the block end (`u32`), the USB frame number (`u16`) and the timer ticks of its
//! SOF packet (`u32`), with the count 1. The program prints one JSON object per line: a tap that both
//! boards heard, a tap of one board alone, or the end of a take.
//!
//! Options: `--pair-statistics FILE` (30 numbers separated by spaces or line ends: mean and variance
//! of the 7 channels of board 0, the same for board 1, then the mean and the variance of the time
//! difference; default: the statistics that the firmware contains), `--prior-taps N`, `--adapt-taps N`
//! (taps of each board, and matched taps, that update the statistics; default: as the firmware),
//! `--no-adapt`, `--threshold-db X`, and `--delay-ms N` (time from the end of the windows of a tap to
//! the arrival of its result at the matcher, for both boards; default 150).

use crate::pipeline::capture::{Capture, Event, Tap};
use crate::pipeline::decision::Fusion;
use crate::pipeline::detect::DetectorOptions;
use crate::pipeline::inputs::{Statistics, CHANNELS, PRIOR_TAPS};
use crate::pipeline::model::{
    output_quantisation, probabilities, Classifier, Embedding, Quantisation, SELF_TEST_BYTES,
};
use crate::pipeline::pair::{LineBuffer, Matched, Matcher, Message, OwnTap, PairHead, TimeStatistics};
use crate::pipeline::shared::SyncPoint;
use crate::pipeline::trained_pair::{BOARDS, TRAINING_MEAN, TRAINING_VARIANCE};
use crate::pipeline::IMU_AXES;
use crate::{i16_at, list};
use nanoglia::{Encoding, ExecutionContext, Global, Graph, Target};
use std::io::Write;
use std::path::Path;

/// Index of the main board in the board order of the model. The other board is the secondary board.
pub const MAIN: usize = 1;
const SECONDARY: usize = 0;
/// Taps that update the statistics after a start, as `ADAPTATION` of the firmware.
const ADAPT_TAPS: u32 = 64;

struct Options {
    statistics: Option<Vec<f64>>,
    prior_taps: f64,
    adapt_taps: u32,
    detector: DetectorOptions,
    delay_us: u64,
}

fn parse(arguments: &[String]) -> Result<(Vec<String>, Options), String> {
    let mut options = Options {
        statistics: None,
        prior_taps: PRIOR_TAPS,
        adapt_taps: ADAPT_TAPS,
        detector: DetectorOptions::DEFAULT,
        delay_us: 150_000,
    };
    let mut positional = Vec::new();
    let mut rest = arguments.iter();
    while let Some(argument) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{argument} needs a value"));
        match argument.as_str() {
            "--pair-statistics" => {
                let text = std::fs::read_to_string(value()?).map_err(|error| error.to_string())?;
                let numbers: Result<Vec<f64>, _> = text.split_whitespace().map(str::parse).collect();
                let expected = 2 * CHANNELS * BOARDS + 2 * (BOARDS - 1);
                match numbers {
                    Ok(numbers) if numbers.len() == expected => options.statistics = Some(numbers),
                    _ => return Err(format!("--pair-statistics needs {expected} numbers")),
                }
            }
            "--prior-taps" => options.prior_taps = value()?.parse().map_err(|_| "bad --prior-taps")?,
            "--adapt-taps" => options.adapt_taps = value()?.parse().map_err(|_| "bad --adapt-taps")?,
            "--no-adapt" => options.adapt_taps = 0,
            "--threshold-db" => options.detector.threshold_db = value()?.parse().map_err(|_| "bad --threshold-db")?,
            "--delay-ms" => options.delay_us = 1000 * value()?.parse::<u64>().map_err(|_| "bad --delay-ms")?,
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => positional.push(other.to_string()),
        }
    }
    Ok((positional, options))
}

/// The statistics of each board and of the time difference.
fn statistics(options: &Options) -> ([Statistics; BOARDS], TimeStatistics) {
    let taps = options.prior_taps;
    let Some(numbers) = &options.statistics else {
        let boards = core::array::from_fn(|board| {
            Statistics::from_prior(&TRAINING_MEAN[board], &TRAINING_VARIANCE[board], taps)
        });
        return (boards, TimeStatistics::from_training(taps));
    };
    let channels = |start: usize| -> [f64; CHANNELS] { core::array::from_fn(|channel| numbers[start + channel]) };
    let boards = core::array::from_fn(|board| {
        Statistics::from_prior(&channels(2 * CHANNELS * board), &channels(2 * CHANNELS * board + CHANNELS), taps)
    });
    let time = 2 * CHANNELS * BOARDS;
    let mean: [f64; BOARDS - 1] = core::array::from_fn(|index| numbers[time + index]);
    let variance: [f64; BOARDS - 1] = core::array::from_fn(|index| numbers[time + BOARDS - 1 + index]);
    let time_statistics = TimeStatistics {
        count: taps,
        mean,
        m2: variance.map(|variance| variance * taps),
    };
    (boards, time_statistics)
}

type Context<'graph, 'model> = ExecutionContext<'graph, 'model, Global, Global>;

/// The three parts of the model. Both boards hold the same encoders.
struct Parts<'graph, 'model> {
    audio: Context<'graph, 'model>,
    imu: Context<'graph, 'model>,
    head: Context<'graph, 'model>,
}

impl Parts<'_, '_> {
    fn quantisations(&self) -> Result<(Quantisation, Quantisation), String> {
        let audio = output_quantisation(&self.audio).map_err(|error| error.to_string())?;
        let imu = output_quantisation(&self.imu).map_err(|error| error.to_string())?;
        Ok((audio, imu))
    }
}

/// Send a message as its text line through a line buffer, as over the serial ports.
fn through_the_line(message: &Message) -> Result<Message, String> {
    let mut buffer = LineBuffer::new();
    let mut received = None;
    for &byte in message.line().iter().chain(b"\r\n") {
        if let Some(result) = buffer.push(byte) {
            received = Some(result);
        }
    }
    match received {
        Some(Ok(message)) => Ok(message),
        other => Err(format!("the message line did not decode: {other:?}")),
    }
}

pub fn run(arguments: &[String]) -> Result<(), String> {
    let (positional, options) = parse(arguments)?;
    if positional.len() < 3 {
        return Err("usage: inference-check pair|pair-windows MODELS FILE... [OPTIONS]".into());
    }
    let read = |path: &Path| std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()));
    let models = Path::new(&positional[1]);
    let audio_bytes = read(&models.join("audio_encoder.tflite"))?;
    let imu_bytes = read(&models.join("imu_encoder.tflite"))?;
    let head_bytes = read(&models.join("head.tflite"))?;
    let load_error = |error: nanoglia::Error| format!("model load failed: {error}");
    let load = |bytes| Graph::load_in(&[bytes], Encoding::Autodetect, Target::Auto, Global).map_err(load_error);
    let (audio_graph, imu_graph, head_graph) = (load(&audio_bytes)?, load(&imu_bytes)?, load(&head_bytes)?);
    let mut arena = [0usize; 2];
    for (name, graph, main_only) in
        [("audio_encoder", &audio_graph, false), ("imu_encoder", &imu_graph, false), ("head", &head_graph, true)]
    {
        let requirements = graph.memory_requirements();
        arena[0] += requirements.arena_bytes(1);
        if !main_only {
            arena[1] += requirements.arena_bytes(1);
        }
        eprintln!(
            "{name}: graph {} B, context {} B, arena {} B",
            requirements.graph_bytes,
            requirements.context_bytes,
            requirements.arena_bytes(1)
        );
    }
    eprintln!("total arena: main board {} B, secondary board {} B", arena[0], arena[1]);
    let mut parts = Parts {
        audio: audio_graph.init_execution_context_in(Global).map_err(load_error)?,
        imu: imu_graph.init_execution_context_in(Global).map_err(load_error)?,
        head: head_graph.init_execution_context_in(Global).map_err(load_error)?,
    };
    let (board_statistics, time_statistics) = statistics(&options);
    let mut classifiers: Vec<Box<Classifier>> =
        board_statistics.iter().map(|statistics| Box::new(Classifier::new(*statistics))).collect();
    let mut head = Box::new(PairHead::new(time_statistics));

    match positional[0].as_str() {
        "pair-windows" => {
            if positional.len() != 4 {
                return Err("usage: inference-check pair-windows MODELS WINDOWS.bin OUTPUT.bin [OPTIONS]".into());
            }
            windows(&read(Path::new(&positional[2]))?, &positional[3], &mut parts, &mut classifiers, &mut head)
        }
        "pair" => {
            let mut state = Replay {
                options,
                parts,
                classifiers,
                head,
                taps: [0; BOARDS],
                matched: 0,
            };
            for (take, path) in positional[2..].iter().enumerate() {
                state.take(take, &read(Path::new(path))?).map_err(|error| format!("{path}: {error}"))?;
            }
            Ok(())
        }
        other => Err(format!("unknown mode {other}")),
    }
}

fn windows(
    bytes: &[u8],
    output: &str,
    parts: &mut Parts,
    classifiers: &mut [Box<Classifier>],
    head: &mut PairHead,
) -> Result<(), String> {
    let record = BOARDS * SELF_TEST_BYTES + 8 * (BOARDS - 1);
    if bytes.is_empty() || bytes.len() % record != 0 {
        return Err(format!("the windows file must hold whole records of {record} bytes"));
    }
    let file = std::fs::File::create(output).map_err(|error| error.to_string())?;
    let mut output = std::io::BufWriter::new(file);
    let mut tap = Box::new(Tap::empty());
    let (audio, imu) = parts.quantisations()?;
    for chunk in bytes.chunks(record) {
        let mut embeddings = [None; BOARDS];
        for (board, slot) in embeddings.iter_mut().enumerate() {
            let stored: &[u8; SELF_TEST_BYTES] =
                chunk[board * SELF_TEST_BYTES..(board + 1) * SELF_TEST_BYTES].try_into().unwrap();
            let training = classifiers[board].statistics;
            let embedding = classifiers[board]
                .stored_embedding(&mut tap, stored, training, &mut parts.audio, &mut parts.imu)
                .map_err(|error| format!("inference failed: {error}"))?;
            // The embedding of a secondary board goes through its message.
            *slot = Some(if board == MAIN {
                embedding
            } else {
                let message = Message {
                    board: board as u8,
                    counter: 0,
                    onset: 0,
                    level_db: 0,
                    embedding,
                };
                through_the_line(&message)?.embedding
            });
        }
        let embeddings: [Embedding; BOARDS] = embeddings.map(Option::unwrap);
        let time = &chunk[BOARDS * SELF_TEST_BYTES..];
        let differences: [f64; BOARDS - 1] = core::array::from_fn(|index| {
            let value = f64::from_le_bytes(time[8 * index..8 * index + 8].try_into().unwrap());
            // The host gives 0, the mean, to a tap without a shared time.
            if value.is_nan() {
                head.time.mean[index]
            } else {
                value
            }
        });
        let steps = head
            .classify(&embeddings, &differences, audio, imu, &mut parts.head, false)
            .map_err(|error| format!("inference failed: {error}"))?;
        let scores = probabilities(&parts.head, &steps).map_err(|error| error.to_string())?;
        for value in head.inputs().iter().chain(&scores) {
            output.write_all(&value.to_le_bytes()).map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// What waits for its arrival at the matcher of the main board.
enum Delivery {
    Own(OwnTap),
    Remote(Message),
}

struct Replay<'graph, 'model> {
    options: Options,
    parts: Parts<'graph, 'model>,
    classifiers: Vec<Box<Classifier>>,
    head: Box<PairHead>,
    /// Taps that each board encoded, over all takes.
    taps: [u32; BOARDS],
    /// Taps that both boards heard, over all takes.
    matched: u32,
}

impl Replay<'_, '_> {
    fn take(&mut self, take: usize, bytes: &[u8]) -> Result<(), String> {
        let mut captures: Vec<Box<Capture>> =
            (0..BOARDS).map(|_| Box::new(Capture::new(self.options.detector))).collect();
        let mut sync: [Option<SyncPoint>; BOARDS] = [None; BOARDS];
        let mut matcher = Matcher::new(MAIN);
        let mut fusion = Fusion::new();
        let mut deliveries: Vec<(u64, Delivery)> = Vec::new();
        // Onset of each message of the secondary board in its microphone stream, by counter.
        let mut sent: Vec<f64> = Vec::new();
        let mut dropped = [0u32; BOARDS];
        let mut samples: Vec<i16> = Vec::new();
        let mut cursor = 0;
        let mut now = 0u64;
        while cursor + 16 <= bytes.len() {
            let kind = bytes[cursor];
            let board = usize::from(bytes[cursor + 1]);
            now = u64::from_le_bytes(bytes[cursor + 2..cursor + 10].try_into().unwrap());
            let timestamp = u32::from_le_bytes(bytes[cursor + 10..cursor + 14].try_into().unwrap());
            let count = usize::from(u16::from_le_bytes(bytes[cursor + 14..cursor + 16].try_into().unwrap()));
            cursor += 16;
            if board >= BOARDS {
                return Err(format!("unknown board {board}"));
            }
            let length = match kind {
                1 => 2 * count,
                2 => 2 * count * IMU_AXES,
                3 => 10,
                other => return Err(format!("unknown record kind {other}")),
            };
            let payload = bytes.get(cursor..cursor + length).ok_or("truncated record")?;
            cursor += length;
            let event = match kind {
                1 => {
                    samples.clear();
                    samples.extend((0..count).map(|index| i16_at(payload, index)));
                    captures[board].push_audio(&samples, timestamp, sync[board].take().as_ref())
                }
                2 => {
                    let block: Vec<[i16; IMU_AXES]> = (0..count)
                        .map(|index| core::array::from_fn(|axis| i16_at(payload, index * IMU_AXES + axis)))
                        .collect();
                    captures[board].push_imu(&block, Some(timestamp))
                }
                _ => {
                    sync[board] = Some(SyncPoint {
                        end_ticks: u32::from_le_bytes(payload[0..4].try_into().unwrap()),
                        frame: u16::from_le_bytes(payload[4..6].try_into().unwrap()),
                        sof_ticks: u32::from_le_bytes(payload[6..10].try_into().unwrap()),
                    });
                    Event::None
                }
            };
            match event {
                Event::None => {}
                Event::Dropped(_) => dropped[board] += 1,
                Event::Tap => {
                    let tap = captures[board].tap();
                    let adapt = self.taps[board] < self.options.adapt_taps;
                    let embedding = self.classifiers[board]
                        .encode(tap, &mut self.parts.audio, &mut self.parts.imu, adapt)
                        .map_err(|error| format!("inference failed: {error}"))?;
                    self.taps[board] += 1;
                    match tap.shared_onset {
                        None => dropped[board] += 1,
                        Some(onset) if board == MAIN => {
                            let own = OwnTap {
                                onset,
                                onset_sample: tap.onset,
                                level_db: tap.level_db,
                                embedding,
                            };
                            deliveries.push((now + self.options.delay_us, Delivery::Own(own)));
                        }
                        Some(onset) => {
                            let message = Message {
                                board: board as u8,
                                counter: sent.len() as u16,
                                onset,
                                level_db: tap.level_db.clamp(0.0, 255.0) as u8,
                                embedding,
                            };
                            sent.push(tap.onset);
                            let received = through_the_line(&message)?;
                            deliveries.push((now + self.options.delay_us, Delivery::Remote(received)));
                        }
                    }
                }
            }
            self.deliver(take, now, &mut deliveries, &mut matcher, &mut fusion, &sent)?;
        }
        // The end of the take: every pending tap arrives, then waits for the timeout.
        let end = now + self.options.delay_us + 2_000_000;
        self.deliver(take, end, &mut deliveries, &mut matcher, &mut fusion, &sent)?;
        println!(
            "{{\"event\":\"end\",\"take\":{take},\"samples\":[{},{}],\"floor_db\":[{},{}],\"dropped\":[{},{}],\
             \"ticks_per_frame\":[{},{}]}}",
            captures[0].position(),
            captures[1].position(),
            captures[0].floor_db(),
            captures[1].floor_db(),
            dropped[0],
            dropped[1],
            captures[0].ticks_per_frame(),
            captures[1].ticks_per_frame(),
        );
        Ok(())
    }

    /// Give the matcher what arrived until `now`, and print its results.
    fn deliver(
        &mut self,
        take: usize,
        now: u64,
        deliveries: &mut Vec<(u64, Delivery)>,
        matcher: &mut Matcher,
        fusion: &mut Fusion,
        sent: &[f64],
    ) -> Result<(), String> {
        let mut index = 0;
        while index < deliveries.len() {
            if deliveries[index].0 > now {
                index += 1;
                continue;
            }
            match deliveries.remove(index) {
                (time, Delivery::Own(own)) => matcher.push_own(own, time),
                (time, Delivery::Remote(message)) => matcher.push_remote(message, time),
            }
        }
        while let Some(result) = matcher.poll(now) {
            match result {
                Matched::OwnOnly(own) => {
                    println!("{{\"event\":\"own_only\",\"take\":{take},\"onset\":{}}}", own.onset_sample);
                }
                Matched::RemoteOnly(message) => {
                    println!(
                        "{{\"event\":\"remote_only\",\"take\":{take},\"onset\":{}}}",
                        sent[usize::from(message.counter)]
                    );
                }
                Matched::Tap {
                    own,
                    messages,
                    differences_ms,
                } => {
                    let remote = messages[SECONDARY].ok_or("a match without the secondary board")?;
                    let embeddings: [Embedding; BOARDS] =
                        core::array::from_fn(|board| messages[board].map_or(own.embedding, |message| message.embedding));
                    let (audio, imu) = self.parts.quantisations()?;
                    let adapt = self.matched < self.options.adapt_taps;
                    let steps = self
                        .head
                        .classify(&embeddings, &differences_ms, audio, imu, &mut self.parts.head, adapt)
                        .map_err(|error| format!("inference failed: {error}"))?;
                    self.matched += 1;
                    let scores = probabilities(&self.parts.head, &steps).map_err(|error| error.to_string())?;
                    let decision = fusion.decide(own.onset_sample, &scores);
                    println!(
                        "{{\"event\":\"tap\",\"take\":{take},\"onset\":{},\"onset_secondary\":{},\
                         \"difference_ms\":{},\"level_db\":{},\"probabilities\":{},\"double\":{},\"zone\":{},\
                         \"confidence\":{}}}",
                        own.onset_sample,
                        sent[usize::from(remote.counter)],
                        differences_ms[0],
                        own.level_db,
                        list(&scores),
                        decision.double,
                        decision.zone,
                        decision.confidence,
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::pair::{
        self_test_main, self_test_secondary, training_statistics, SELF_TEST_MAIN_BYTES, SELF_TEST_SECONDARY_BYTES,
    };
    use crate::pipeline::ZONES;

    /// The self-tests of the two roles of the firmware, with their models and stored taps, pass on the
    /// PC kernels. A changed stored value fails.
    #[test]
    fn the_self_tests_of_the_pair_firmware_pass() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../firmware/inference/models/pair");
        let read = |name: &str| std::fs::read(models.join(name)).unwrap();
        let (audio_bytes, imu_bytes, head_bytes) =
            (read("audio_encoder.tflite"), read("imu_encoder.tflite"), read("head.tflite"));
        let load = |bytes| Graph::load_in(&[bytes], Encoding::Autodetect, Target::Auto, Global).unwrap();
        let (audio_graph, imu_graph, head_graph) = (load(&audio_bytes), load(&imu_bytes), load(&head_bytes));
        let mut audio = audio_graph.init_execution_context_in(Global).unwrap();
        let mut imu = imu_graph.init_execution_context_in(Global).unwrap();
        let mut head = head_graph.init_execution_context_in(Global).unwrap();
        let mut tap = Box::new(Tap::empty());

        let mut stored: [u8; SELF_TEST_SECONDARY_BYTES] = read("self_test_secondary.bin").try_into().unwrap();
        let mut classifier = Box::new(Classifier::new(training_statistics(SECONDARY, PRIOR_TAPS)));
        let before = classifier.statistics.mean;
        assert!(self_test_secondary(SECONDARY, &mut classifier, &mut tap, &stored, &mut audio, &mut imu).unwrap());
        assert_eq!(classifier.statistics.mean, before);
        // The windows of the main board give another embedding.
        stored[2 * 100] ^= 0x40;
        stored[2 * 101] ^= 0x40;
        assert!(!self_test_secondary(SECONDARY, &mut classifier, &mut tap, &stored, &mut audio, &mut imu).unwrap());

        let mut stored: [u8; SELF_TEST_MAIN_BYTES] = read("self_test_main.bin").try_into().unwrap();
        let mut classifier = Box::new(Classifier::new(training_statistics(MAIN, PRIOR_TAPS)));
        assert!(self_test_main(MAIN, &mut classifier, &mut tap, &stored, &mut audio, &mut imu, &mut head).unwrap());
        // The stored tap has one clear zone, so the test is not trivial.
        let expected = &stored[SELF_TEST_MAIN_BYTES - ZONES..];
        assert!(expected.iter().any(|&byte| byte as i8 > 0));
        stored[SELF_TEST_MAIN_BYTES - 1] = stored[SELF_TEST_MAIN_BYTES - 1].wrapping_add(1);
        assert!(!self_test_main(MAIN, &mut classifier, &mut tap, &stored, &mut audio, &mut imu, &mut head).unwrap());
    }
}
