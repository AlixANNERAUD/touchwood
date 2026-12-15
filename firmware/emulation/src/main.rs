#![no_std]
#![no_main]

mod parity;
#[path = "../../benchmark/src/parts.rs"]
mod parts;
#[allow(dead_code)]
#[path = "../../inference/src/pipeline/mod.rs"]
mod pipeline;
mod report;

use core::ops::ControlFlow;
use cortex_m_rt::entry;
use nanoglia::{Arena, Encoding, Graph, Observer, OpInfo, Target};
use parts::{fill_input, fnv1a, Aligned, Part, INPUTS, PARTS};
use pipeline::capture::Tap;
use pipeline::inputs::{Statistics, PRIOR_TAPS};
use pipeline::model::{Classifier, SELF_TEST_BYTES};
use pipeline::ZONES;
use static_cell::StaticCell;

macro_rules! println {
    ($($arg:tt)*) => { report::line(format_args!($($arg)*)) };
}

// The host supplies the instruction count on each read during profiling.
// The validation pass has no instruction hook and reads zero.
#[no_mangle]
static mut BENCH_COUNT: u32 = 0;

fn count() -> u32 {
    // SAFETY: the host writes this aligned word only when a read traps.
    unsafe { core::ptr::addr_of!(BENCH_COUNT).read_volatile() }
}

struct Counter {
    start: u32,
    instructions: [u32; 32],
}

impl Observer for Counter {
    fn before(&mut self, _: &OpInfo<'_>) -> ControlFlow<()> {
        self.start = count();
        ControlFlow::Continue(())
    }

    fn after(&mut self, op: &OpInfo<'_>, _: &nanoglia::Result<()>) {
        self.instructions[op.index()] = count() - self.start;
    }
}

fn benchmark(part: &Part, memory: &mut [u8]) {
    let arena = Arena::new(memory);
    let graph =
        Graph::load_in(&[&part.model.0], Encoding::Autodetect, Target::Auto, &arena).unwrap();
    let mut context = graph.init_execution_context_in(&arena).unwrap();
    let zero_point = graph.input(0).unwrap().quant.zero_point();
    if count() == 0 {
        let mut checksums = [0; INPUTS];
        for (index, checksum) in checksums.iter_mut().enumerate() {
            fill_input(
                context.input_mut(0).unwrap().bytes_mut(),
                part.seed,
                index,
                zero_point,
            );
            context.compute().unwrap();
            *checksum = fnv1a(context.output(0).unwrap().bytes());
        }
        println!(
            "width-{}/{} arena={} fnv1a={:08x?}",
            part.width,
            part.name,
            arena.used(),
            checksums
        );
        return;
    }
    fill_input(
        context.input_mut(0).unwrap().bytes_mut(),
        part.seed,
        0,
        zero_point,
    );
    let start = count();
    context.compute().unwrap();
    let instructions = count() - start;
    let checksum = fnv1a(context.output(0).unwrap().bytes());
    println!(
        "profile width-{}/{} instructions={}",
        part.width, part.name, instructions
    );
    fill_input(
        context.input_mut(0).unwrap().bytes_mut(),
        part.seed,
        0,
        zero_point,
    );
    let mut counter = Counter {
        start: 0,
        instructions: [0; 32],
    };
    context.compute_with(&mut counter).unwrap();
    assert_eq!(fnv1a(context.output(0).unwrap().bytes()), checksum);
    for (index, instructions) in counter.instructions[..graph.operator_count()]
        .iter()
        .enumerate()
    {
        println!(
            "  {} {} instructions={}",
            index,
            graph.kernel_name(index).unwrap(),
            instructions
        );
    }
}

macro_rules! model {
    ($name:literal) => {{
        static MODEL: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(
            "../../inference/models/",
            $name,
            ".tflite"
        )));
        &MODEL.0
    }};
}

fn inference(memory: &mut [u8]) {
    let arena = Arena::new(memory);
    let load =
        |bytes| Graph::load_in(&[bytes], Encoding::Autodetect, Target::Auto, &arena).unwrap();
    let audio = load(model!("audio_encoder"));
    let imu = load(model!("imu_encoder"));
    let head = load(model!("head"));
    let mut audio = audio.init_execution_context_in(&arena).unwrap();
    let mut imu = imu.init_execution_context_in(&arena).unwrap();
    let mut head = head.init_execution_context_in(&arena).unwrap();
    static CLASSIFIER: StaticCell<Classifier> = StaticCell::new();
    static TAP: StaticCell<Tap> = StaticCell::new();
    let classifier =
        CLASSIFIER.init_with(|| Classifier::new(Statistics::from_training(PRIOR_TAPS)));
    let tap = TAP.init_with(Tap::empty);
    println!("inference arena={}", arena.used());
    let mut check = |windows, expected: &[u8; ZONES]| {
        let expected = expected.map(|byte| byte as i8);
        let matches = classifier
            .self_test(tap, windows, &expected, &mut audio, &mut imu, &mut head)
            .unwrap();
        let actual = head.output(0).unwrap();
        println!("  head={:?}", actual.as_slice::<i8>().unwrap());
        assert!(matches, "expected {:?}", expected);
    };
    check(
        include_bytes!("../../inference/models/self_test_windows.bin"),
        include_bytes!("../../inference/models/self_test_expected.bin"),
    );
    println!("self-test passed");
    let records = include_bytes!(env!("SESSION_WINDOWS"));
    assert!(!records.is_empty());
    for (index, record) in records.chunks(SELF_TEST_BYTES + ZONES).enumerate() {
        println!("session 2 window {}", index);
        let (windows, expected) = record.split_at(SELF_TEST_BYTES);
        check(windows.try_into().unwrap(), expected.try_into().unwrap());
    }
}

#[entry]
fn main() -> ! {
    static MEMORY: StaticCell<[u8; 65536]> = StaticCell::new();
    let memory = MEMORY.init_with(|| [0; 65536]);
    for part in &PARTS {
        benchmark(part, memory);
    }
    if count() != 0 {
        report::finish(1);
    }
    let mut reference = include_bytes!(env!("PORTABLE_OUTPUTS")).as_slice();
    parity::run(memory, |bytes| {
        let (expected, rest) = reference.split_at(bytes.len());
        if let Some(index) = bytes.iter().zip(expected).position(|(a, b)| a != b) {
            panic!(
                "portable output mismatch at byte {index}: {} expected {}",
                bytes[index], expected[index]
            );
        }
        reference = rest;
    });
    assert!(reference.is_empty());
    println!("random input checks passed");
    inference(&mut memory[..32768]);
    report::finish(1)
}
