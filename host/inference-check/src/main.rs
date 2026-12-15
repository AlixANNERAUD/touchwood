//! Run the tap pipeline of `firmware/inference` on the host.
//!
//! The module `pipeline` is the source of the firmware, compiled for the host. Thus the windows, the
//! model inputs and the decisions of this program are those of the firmware, except for the kernels:
//! the host uses the portable C paths of CMSIS-NN, the board its Arm paths.
//!
//! Usage:
//!
//! ```text
//! inference-check windows MODELS WINDOWS.bin OUTPUT.bin [OPTIONS]
//! inference-check stream MODELS STREAM.bin... [OPTIONS]
//! ```
//!
//! `MODELS` holds `audio_encoder.tflite`, `imu_encoder.tflite` and `head.tflite`. All files are
//! little-endian.
//!
//! `windows`: `WINDOWS.bin` holds one record per tap: 800 `i16` of the microphone window, then 100
//! samples of 6 `i16` of the IMU window. `OUTPUT.bin` gets one record per tap, all `f32`: the 800
//! microphone inputs, the 600 IMU inputs, the 49 head inputs and the 8 zone probabilities. The
//! statistics do not change between the taps.
//!
//! `stream`: each `STREAM.bin` is one take as the firmware receives it, a sequence of records in time
//! order: kind (`u8`: 1 = microphone, 2 = IMU), board timestamp in microseconds (`u32`), sample count
//! (`u16`), then the samples (`i16`, 6 for each IMU sample). Each take starts a new capture. The
//! statistics continue from one take to the next. The program prints one JSON object per line: a tap,
//! a dropped tap, or the end of a take.
//!
//! The modes `pair-windows` and `pair` run the two-board firmware: see `pair_replay.rs`.
//!
//! Options:
//!
//! - `--mean A,B,...` and `--variance A,B,...`: training statistics of the 7 channels (default: the
//!   statistics that the firmware contains);
//! - `--prior-taps N`: weight of the training statistics in taps (default: as the firmware);
//! - `--no-adapt`: the taps do not update the statistics;
//! - `--threshold-db X`: threshold of the detector (default: as the firmware);
//! - `--inputs FILE` (`stream` only): write the record of `windows` for each tap to `FILE`.

#[allow(dead_code)]
#[path = "../../../firmware/inference/src/pipeline/mod.rs"]
mod pipeline;

mod pair_replay;

use nanoglia::{Encoding, Global, Graph, Target};
use pipeline::capture::{Capture, Event, Tap};
use pipeline::decision::Fusion;
use pipeline::detect::DetectorOptions;
use pipeline::inputs::{Statistics, CHANNELS, PRIOR_TAPS};
use pipeline::model::Classifier;
use pipeline::{AUDIO_LEN, IMU_AXES, IMU_LEN};
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

struct Options {
    mean: Option<Vec<f64>>,
    variance: Option<Vec<f64>>,
    prior_taps: f64,
    adapt: bool,
    detector: DetectorOptions,
    inputs: Option<String>,
}

fn numbers(text: &str) -> Result<Vec<f64>, String> {
    let values: Result<Vec<f64>, _> = text.split(',').map(str::parse).collect();
    match values {
        Ok(values) if values.len() == CHANNELS => Ok(values),
        _ => Err(format!("expected {CHANNELS} numbers separated by commas, got {text:?}")),
    }
}

/// Split the arguments into positional arguments and options.
fn parse(arguments: &[String]) -> Result<(Vec<String>, Options), String> {
    let mut options = Options {
        mean: None,
        variance: None,
        prior_taps: PRIOR_TAPS,
        adapt: true,
        detector: DetectorOptions::DEFAULT,
        inputs: None,
    };
    let mut positional = Vec::new();
    let mut rest = arguments.iter();
    while let Some(argument) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{argument} needs a value"));
        match argument.as_str() {
            "--mean" => options.mean = Some(numbers(value()?)?),
            "--variance" => options.variance = Some(numbers(value()?)?),
            "--prior-taps" => options.prior_taps = value()?.parse().map_err(|_| "bad --prior-taps")?,
            "--threshold-db" => options.detector.threshold_db = value()?.parse().map_err(|_| "bad --threshold-db")?,
            "--inputs" => options.inputs = Some(value()?.clone()),
            "--no-adapt" => options.adapt = false,
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => positional.push(other.to_string()),
        }
    }
    if options.mean.is_some() != options.variance.is_some() {
        return Err("give --mean and --variance together".into());
    }
    Ok((positional, options))
}

fn statistics(options: &Options) -> Statistics {
    let mut statistics = Statistics::from_training(options.prior_taps);
    if let (Some(mean), Some(variance)) = (&options.mean, &options.variance) {
        for channel in 0..CHANNELS {
            statistics.mean[channel] = mean[channel];
            statistics.m2[channel] = variance[channel] * statistics.count[channel];
        }
    }
    statistics
}

fn i16_at(bytes: &[u8], index: usize) -> i16 {
    i16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]])
}

fn list(values: &[f32]) -> String {
    let items: Vec<String> = values.iter().map(|value| format!("{value}")).collect();
    format!("[{}]", items.join(","))
}

fn write_record(file: &mut impl Write, classifier: &Classifier, probabilities: &[f32]) -> std::io::Result<()> {
    let (audio, imu, head) = classifier.inputs();
    for values in [audio, imu, head, probabilities] {
        for value in values {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    Ok(())
}

fn run(arguments: &[String]) -> Result<(), String> {
    if arguments.first().is_some_and(|mode| mode.starts_with("pair")) {
        return pair_replay::run(arguments);
    }
    let (positional, options) = parse(arguments)?;
    if positional.len() < 3 {
        return Err("usage: inference-check windows|stream MODELS FILE... [OPTIONS]".into());
    }
    let read = |path: &Path| std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()));
    let models = Path::new(&positional[1]);
    let audio_bytes = read(&models.join("audio_encoder.tflite"))?;
    let imu_bytes = read(&models.join("imu_encoder.tflite"))?;
    let head_bytes = read(&models.join("head.tflite"))?;
    let load_error = |error: nanoglia::Error| format!("model load failed: {error}");
    let audio_graph =
        Graph::load_in(&[&audio_bytes], Encoding::Autodetect, Target::Auto, Global).map_err(load_error)?;
    let imu_graph = Graph::load_in(&[&imu_bytes], Encoding::Autodetect, Target::Auto, Global).map_err(load_error)?;
    let head_graph = Graph::load_in(&[&head_bytes], Encoding::Autodetect, Target::Auto, Global).map_err(load_error)?;
    let mut arena = 0;
    for (name, graph) in [("audio_encoder", &audio_graph), ("imu_encoder", &imu_graph), ("head", &head_graph)] {
        let requirements = graph.memory_requirements();
        arena += requirements.arena_bytes(1);
        eprintln!(
            "{name}: graph {} B, context {} B, arena {} B",
            requirements.graph_bytes,
            requirements.context_bytes,
            requirements.arena_bytes(1)
        );
    }
    eprintln!("total arena {arena} B");
    let mut audio_encoder = audio_graph.init_execution_context_in(Global).map_err(load_error)?;
    let mut imu_encoder = imu_graph.init_execution_context_in(Global).map_err(load_error)?;
    let mut head = head_graph.init_execution_context_in(Global).map_err(load_error)?;
    let mut classifier = Box::new(Classifier::new(statistics(&options)));

    if positional[0] == "windows" {
        if positional.len() != 4 {
            return Err("usage: inference-check windows MODELS WINDOWS.bin OUTPUT.bin [OPTIONS]".into());
        }
        let bytes = read(Path::new(&positional[2]))?;
        let record = 2 * (AUDIO_LEN + IMU_LEN * IMU_AXES);
        if bytes.is_empty() || bytes.len() % record != 0 {
            return Err(format!("the windows file must hold whole records of {record} bytes"));
        }
        let file = std::fs::File::create(&positional[3]).map_err(|error| error.to_string())?;
        let mut output = std::io::BufWriter::new(file);
        let mut tap = Box::new(Tap::empty());
        for chunk in bytes.chunks(record) {
            for (index, sample) in tap.audio.iter_mut().enumerate() {
                *sample = i16_at(chunk, index);
            }
            for (index, sample) in tap.imu.iter_mut().enumerate() {
                for (axis, value) in sample.iter_mut().enumerate() {
                    *value = i16_at(chunk, AUDIO_LEN + index * IMU_AXES + axis);
                }
            }
            let probabilities = classifier
                .classify(&tap, &mut audio_encoder, &mut imu_encoder, &mut head, false)
                .map_err(|error| format!("inference failed: {error}"))?;
            write_record(&mut output, &classifier, &probabilities).map_err(|error| error.to_string())?;
        }
        return Ok(());
    }
    if positional[0] != "stream" {
        return Err(format!("unknown mode {}", positional[0]));
    }

    let mut inputs = match &options.inputs {
        Some(path) => {
            let file = std::fs::File::create(path).map_err(|error| error.to_string())?;
            Some(std::io::BufWriter::new(file))
        }
        None => None,
    };
    for (take, path) in positional[2..].iter().enumerate() {
        let bytes = read(Path::new(path))?;
        let mut capture = Box::new(Capture::new(options.detector));
        let mut fusion = Fusion::new();
        let mut samples: Vec<i16> = Vec::new();
        let mut cursor = 0;
        while cursor + 7 <= bytes.len() {
            let kind = bytes[cursor];
            let timestamp = u32::from_le_bytes(bytes[cursor + 1..cursor + 5].try_into().unwrap());
            let count = usize::from(u16::from_le_bytes(bytes[cursor + 5..cursor + 7].try_into().unwrap()));
            cursor += 7;
            let width = if kind == 1 { 1 } else { IMU_AXES };
            let payload = bytes
                .get(cursor..cursor + 2 * count * width)
                .ok_or(format!("{path}: truncated record"))?;
            cursor += payload.len();
            let event = match kind {
                1 => {
                    samples.clear();
                    samples.extend((0..count).map(|index| i16_at(payload, index)));
                    capture.push_audio(&samples, timestamp, None)
                }
                2 => {
                    let block: Vec<[i16; IMU_AXES]> = (0..count)
                        .map(|index| core::array::from_fn(|axis| i16_at(payload, index * IMU_AXES + axis)))
                        .collect();
                    capture.push_imu(&block, Some(timestamp))
                }
                other => return Err(format!("{path}: unknown record kind {other}")),
            };
            match event {
                Event::None => {}
                Event::Dropped(reason) => {
                    println!("{{\"event\":\"dropped\",\"take\":{take},\"reason\":\"{reason:?}\"}}");
                }
                Event::Tap => {
                    let tap = capture.tap();
                    let probabilities = classifier
                        .classify(tap, &mut audio_encoder, &mut imu_encoder, &mut head, options.adapt)
                        .map_err(|error| format!("inference failed: {error}"))?;
                    let decision = fusion.decide(tap.onset, &probabilities);
                    if let Some(file) = &mut inputs {
                        write_record(file, &classifier, &probabilities).map_err(|error| error.to_string())?;
                    }
                    println!(
                        "{{\"event\":\"tap\",\"take\":{take},\"onset\":{},\"picked\":{},\"level_db\":{},\
                         \"imu_start\":{},\"probabilities\":{},\"double\":{},\"zone\":{},\"confidence\":{}}}",
                        tap.onset,
                        tap.picked,
                        tap.level_db,
                        tap.imu_start,
                        list(&probabilities),
                        decision.double,
                        decision.zone,
                        decision.confidence,
                    );
                }
            }
        }
        println!(
            "{{\"event\":\"end\",\"take\":{take},\"samples\":{},\"floor_db\":{},\"imu_rate\":{}}}",
            capture.position(),
            capture.floor_db(),
            capture.imu_rate(),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pipeline::model::SELF_TEST_BYTES;
    use pipeline::ZONES;

    /// The self-test of the firmware, with its models and its stored tap, passes on the PC kernels.
    #[test]
    fn the_self_test_of_the_firmware_passes() {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../firmware/inference/models");
        let read = |name: &str| std::fs::read(models.join(name)).unwrap();
        let (audio_bytes, imu_bytes, head_bytes) =
            (read("audio_encoder.tflite"), read("imu_encoder.tflite"), read("head.tflite"));
        let load = |bytes| Graph::load_in(&[bytes], Encoding::Autodetect, Target::Auto, Global).unwrap();
        let (audio_graph, imu_graph, head_graph) = (load(&audio_bytes), load(&imu_bytes), load(&head_bytes));
        let mut audio_encoder = audio_graph.init_execution_context_in(Global).unwrap();
        let mut imu_encoder = imu_graph.init_execution_context_in(Global).unwrap();
        let mut head = head_graph.init_execution_context_in(Global).unwrap();
        let windows: [u8; SELF_TEST_BYTES] = read("self_test_windows.bin").try_into().unwrap();
        let expected: [u8; ZONES] = read("self_test_expected.bin").try_into().unwrap();
        let mut expected = expected.map(|byte| byte as i8);
        let mut classifier = Box::new(Classifier::new(Statistics::from_training(PRIOR_TAPS)));
        let mut tap = Box::new(Tap::empty());
        let mut run = |expected: &[i8; ZONES]| {
            classifier
                .self_test(&mut tap, &windows, expected, &mut audio_encoder, &mut imu_encoder, &mut head)
                .unwrap()
        };
        assert!(run(&expected));
        // The stored tap has one clear zone, so the test is not trivial. A wrong output fails.
        assert!(expected.iter().any(|&step| step > 0));
        expected[0] = expected[0].wrapping_add(1);
        assert!(!run(&expected));
    }
}
