//! Benchmark of the int8 CNN parts of touchwood on the board: time and memory.
//!
//! The firmware holds the three parts of the PyTorch CNN (audio encoder, IMU encoder, head) at
//! width 1 and at width 2, in `models/width-1` and `models/width-2`. On each serial connection
//! (the host sets DTR), it runs every part on a fixed input.
//!
//! Each part runs twice, with the flash instruction cache off and then on (field `cache`). The cache
//! (`NVMC.ICACHECNF.CACHEEN`) is off after a reset and nothing in the firmware enables it, unless the
//! bootloader does: the line `benchmark` gives its state at the start (`cache_at_start`).
//!
//! The firmware prints `key=value` lines:
//!
//! - `part`: sizes of the model and of the memory that nanoglia needs;
//! - `time`: CPU cycles and microseconds of one inference (minimum, mean, maximum);
//! - `output`: a checksum (FNV-1a, 32 bits) and the first bytes of the int8 output;
//! - `operator`: CPU cycles of each operator in one extra run;
//! - `end`: the last line of the session.
//!
//! The host script `host/scripts/board_benchmark.py` reads these lines, compares the checksums
//! with the ones that LiteRT computes on the same inputs, and writes a table.
//!
//! The inputs of each part are fixed pseudo-random sequences, so the firmware needs no test data:
//! see [`fill_input`]. Each part runs on [`INPUTS`] inputs of different amplitude for the checksums,
//! because a noise input of one amplitude leaves most outputs of an encoder at the minimum. The time
//! uses the first input only: the time of an int8 kernel does not depend on the values of its input.
#![no_std]
#![no_main]

use board::{Serial, UsbDriver};
use core::fmt::{self, Write};
use core::ops::ControlFlow;
use cortex_m::peripheral::DWT;
use embassy_executor::Spawner;
use embassy_usb::driver::EndpointError;
use embassy_usb::UsbDevice;
use nanoglia::{Arena, Encoding, Graph, Observer, OpInfo, Target};
use panic_halt as _;

/// Clock of the CPU (the nRF52840 runs at a fixed 64 MHz), in hertz. The DWT cycle counter
/// counts at this rate.
const CLOCK_HZ: u32 = 64_000_000;
/// Timed inferences of each part in each cache state, on the first input. They follow the checksum
/// inferences. The cycles of the very first inference are reported as `cycles_first`.
const RUNS: u32 = 100;
/// Inputs of each part for the checksums. `AMPLITUDES` gives the size of the noise of each one.
const INPUTS: usize = 5;
/// Noise of each input, in int8 steps around the zero point of the input tensor (128 is the full range).
const AMPLITUDES: [i32; INPUTS] = [8, 16, 32, 64, 128];
/// Largest input tensor of the parts, in bytes (the audio encoder: 800).
const MAX_INPUT: usize = 1024;
/// Output bytes printed in hexadecimal at most (the audio encoder: 32).
const MAX_OUTPUT: usize = 64;
/// Operators timed at most in one part.
const MAX_OPERATORS: usize = 32;

/// The model bytes, 16-byte aligned like the TFLite converter expects.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

/// One part of the CNN at one width.
struct Part {
    width: u8,
    name: &'static str,
    model: &'static Aligned<[u8]>,
    /// Seed of the input generator, the same in the host script.
    seed: u32,
}

macro_rules! part {
    ($width:literal, $name:literal, $seed:expr) => {
        Part {
            width: $width,
            name: $name,
            model: &Aligned(*include_bytes!(concat!("../models/width-", $width, "/", $name, ".tflite"))),
            seed: $seed,
        }
    };
}

/// The seeds are the ASCII codes of the names: "AUDI", "IMU ", "HEAD".
const AUDIO_SEED: u32 = 0x4155_4449;
const IMU_SEED: u32 = 0x494D_5520;
const HEAD_SEED: u32 = 0x4845_4144;

static PARTS: [Part; 6] = [
    part!(1, "audio_encoder", AUDIO_SEED),
    part!(1, "imu_encoder", IMU_SEED),
    part!(1, "head", HEAD_SEED),
    part!(2, "audio_encoder", AUDIO_SEED),
    part!(2, "imu_encoder", IMU_SEED),
    part!(2, "head", HEAD_SEED),
];

/// Working memory of nanoglia (graph and execution context of one part at a time). The largest
/// part, the audio encoder at width 2, needs 30591 B on the PC. The line `part` gives the use on
/// the board. The margin allows a larger model, for example a wider fit.
const MEMORY_BYTES: usize = 64 * 1024;
static mut MEMORY: [u8; MEMORY_BYTES] = [0; MEMORY_BYTES];

/// Format and send one line; `?` on it ends the session when the host closes the port.
macro_rules! say {
    ($serial:expr, $($arg:tt)*) => {
        say($serial, format_args!($($arg)*)).await
    };
}

/// A line of text in a fixed buffer, truncated past 256 bytes.
struct Text {
    data: [u8; 256],
    len: usize,
}

impl Write for Text {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let n = bytes.len().min(self.data.len() - self.len);
        self.data[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}

async fn say(serial: &mut Serial, args: fmt::Arguments<'_>) -> Result<(), EndpointError> {
    let mut text = Text { data: [0; 256], len: 0 };
    let _ = text.write_fmt(args);
    board::write_all(serial, &text.data[..text.len]).await
}

#[embassy_executor::task]
async fn usb_task(mut device: UsbDevice<'static, UsbDriver>) -> ! {
    device.run().await
}

#[embassy_executor::main]
async fn main(spawner: Spawner) {
    let p = board::init();
    // The DWT cycle counter times the inferences.
    let mut cp = cortex_m::Peripherals::take().unwrap();
    cp.DCB.enable_trace();
    cp.DWT.enable_cycle_counter();
    // The instruction cache of the flash is part of what the benchmark compares: `measure` sets it.
    let cache_at_start = cache_enabled();
    let (device, mut serial) = board::usb_serial(p.USBD, "touchwood benchmark");
    spawner.spawn(usb_task(device).unwrap());

    loop {
        serial.wait_connection().await;
        // `wait_connection` returns as soon as the USB device is configured, also after the host
        // closed the port: wait for DTR, which a program sets when it opens the port.
        while !serial.dtr() {
            board::handle_bootloader_touch(&serial);
            embassy_time::Timer::after_millis(50).await;
        }
        board::handle_bootloader_touch(&serial);
        // Ends with Err when the host closes the port: wait for the next connection.
        let _ = session(&mut serial, cache_at_start).await;
    }
}

/// One measurement pass over the six parts, then wait until the host closes the port.
async fn session(serial: &mut Serial, cache_at_start: bool) -> Result<(), EndpointError> {
    // A first line break ends any bytes of an earlier session that the host still holds.
    say!(
        serial,
        "\r\nbenchmark version=1 board={:016x} clock_hz={CLOCK_HZ} runs={RUNS} memory_bytes={MEMORY_BYTES} \
         cache_at_start={}\r\n",
        board::device_id(),
        u8::from(cache_at_start)
    )?;
    for part in &PARTS {
        for cache in [false, true] {
            match measure(serial, part, cache).await {
                Ok(measurement) => report(serial, part, cache, &measurement).await?,
                // The host closed the port: stop at once.
                Err(Failure::Disconnected) => return Err(EndpointError::Disabled),
                Err(failure) => say!(
                    serial,
                    "error width={} name={} cache={} message={failure}\r\n",
                    part.width,
                    part.name,
                    cache_name(cache)
                )?,
            }
        }
    }
    say!(serial, "end\r\n")?;
    // Keep the session open until the host lowers DTR. The host script lowers it for 0.5 s to ask
    // for a new pass, so the poll period stays well under that.
    loop {
        embassy_time::Timer::after_millis(100).await;
        board::handle_bootloader_touch(serial);
        if !serial.dtr() {
            return Err(EndpointError::Disabled);
        }
    }
}

enum Failure {
    Library(nanoglia::Error),
    Size(&'static str),
    /// DTR dropped: the host closed the port.
    Disconnected,
}

impl From<nanoglia::Error> for Failure {
    fn from(error: nanoglia::Error) -> Self {
        Failure::Library(error)
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Library(error) => write!(f, "{error}"),
            Failure::Size(text) => f.write_str(text),
            Failure::Disconnected => f.write_str("the host closed the port"),
        }
    }
}

/// Everything that one part measures.
struct Measurement {
    tflite_bytes: usize,
    graph_bytes: usize,
    context_bytes: usize,
    arena_used: usize,
    arena_capacity: usize,
    input_bytes: usize,
    output_bytes: usize,
    cycles_first: u32,
    cycles_min: u32,
    cycles_max: u32,
    cycles_total: u64,
    /// FNV-1a of the output for each of the `INPUTS` inputs.
    checksums: [u32; INPUTS],
    /// Every timed inference gave the same output as the first one.
    stable: bool,
    output: [u8; MAX_OUTPUT],
    operators: usize,
    kernels: [&'static str; MAX_OPERATORS],
    operator_cycles: [u32; MAX_OPERATORS],
}

/// Set the flash instruction cache (`NVMC.ICACHECNF.CACHEEN`).
fn set_cache(enabled: bool) {
    embassy_nrf::pac::NVMC.icachecnf().modify(|w| w.set_cacheen(enabled));
}

fn cache_enabled() -> bool {
    embassy_nrf::pac::NVMC.icachecnf().read().cacheen()
}

fn cache_name(enabled: bool) -> &'static str {
    if enabled {
        "on"
    } else {
        "off"
    }
}

/// Load one part into the arena, run it once on each of the `INPUTS` inputs for the checksums, then
/// `RUNS` times on the first input and time each of these runs. The flash instruction cache is
/// `cache` during all the inferences.
///
/// The arena is built again for each call, so the parts share the same memory. The timed region
/// holds `compute` only: the input copy and the checksum are outside. USB interrupts can still run
/// inside the region and add cycles to the maximum. The function stops with `Disconnected` when the
/// host lowers DTR.
async fn measure(serial: &mut Serial, part: &Part, cache: bool) -> Result<Measurement, Failure> {
    // SAFETY: `session` is the only user of `MEMORY`, and it runs one `measure` at a time.
    let arena = Arena::new(unsafe { &mut *core::ptr::addr_of_mut!(MEMORY) });
    let model: &[u8] = &part.model.0;
    let graph = Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, &arena)?;
    let mut ctx = graph.init_execution_context_in(&arena)?;

    let input_tensor = graph.input(0)?;
    let input_bytes = input_tensor.byte_len().ok_or(Failure::Size("dynamic input"))?;
    let zero_point = input_tensor.quant.zero_point();
    let output_bytes = graph.output(0)?.byte_len().ok_or(Failure::Size("dynamic output"))?;
    if input_bytes > MAX_INPUT {
        return Err(Failure::Size("the input is larger than MAX_INPUT"));
    }
    let mut input = [0u8; MAX_INPUT];
    let input = &mut input[..input_bytes];

    let operators = graph.operator_count();
    let mut measurement = Measurement {
        tflite_bytes: model.len(),
        graph_bytes: graph.graph_bytes(),
        context_bytes: graph.context_bytes(),
        arena_used: arena.used(),
        arena_capacity: arena.capacity(),
        input_bytes,
        output_bytes,
        cycles_first: 0,
        cycles_min: u32::MAX,
        cycles_max: 0,
        cycles_total: 0,
        checksums: [0; INPUTS],
        stable: true,
        output: [0; MAX_OUTPUT],
        operators,
        kernels: [""; MAX_OPERATORS],
        operator_cycles: [0; MAX_OPERATORS],
    };
    for (i, kernel) in measurement.kernels.iter_mut().enumerate().take(operators) {
        *kernel = graph.kernel_name(i).unwrap_or("?");
    }

    // Set the cache state before the first inference. `cycles_first` is the first inference after the change.
    set_cache(false);
    set_cache(cache);
    // Complete the register writes before the next instruction fetch.
    cortex_m::asm::dsb();
    cortex_m::asm::isb();

    // Checksum pass: one inference on each input. The first one also gives `cycles_first` and the
    // bytes of the output that the report prints.
    for k in 0..INPUTS {
        if !serial.dtr() {
            return Err(Failure::Disconnected);
        }
        fill_input(input, part.seed, k, zero_point);
        // The memory plan reuses the input tensor: write it again before every run.
        ctx.input_mut(0)?.bytes_mut().copy_from_slice(input);
        let start = DWT::cycle_count();
        ctx.compute()?;
        let cycles = DWT::cycle_count().wrapping_sub(start);
        let output = ctx.output(0)?;
        measurement.checksums[k] = fnv1a(output.bytes());
        if k == 0 {
            measurement.cycles_first = cycles;
            let shown = output.bytes().len().min(MAX_OUTPUT);
            measurement.output[..shown].copy_from_slice(&output.bytes()[..shown]);
        }
        embassy_futures::yield_now().await;
    }

    // Timed pass: `RUNS` inferences on the first input, written again before each run.
    fill_input(input, part.seed, 0, zero_point);
    for _ in 0..RUNS {
        if !serial.dtr() {
            return Err(Failure::Disconnected);
        }
        ctx.input_mut(0)?.bytes_mut().copy_from_slice(input);
        let start = DWT::cycle_count();
        ctx.compute()?;
        let cycles = DWT::cycle_count().wrapping_sub(start);
        measurement.cycles_min = measurement.cycles_min.min(cycles);
        measurement.cycles_max = measurement.cycles_max.max(cycles);
        measurement.cycles_total += u64::from(cycles);
        measurement.stable &= fnv1a(ctx.output(0)?.bytes()) == measurement.checksums[0];
        // Let the USB task run between the inferences, so that the host sees a live port.
        embassy_futures::yield_now().await;
        board::handle_bootloader_touch(serial);
    }

    // One more run with an observer: cycles of each operator.
    ctx.input_mut(0)?.bytes_mut().copy_from_slice(input);
    let mut profiler = Profiler { start: 0, cycles: [0; MAX_OPERATORS] };
    ctx.compute_with(&mut profiler)?;
    measurement.operator_cycles = profiler.cycles;
    Ok(measurement)
}

async fn report(serial: &mut Serial, part: &Part, cache: bool, m: &Measurement) -> Result<(), EndpointError> {
    let (width, name, cache) = (part.width, part.name, cache_name(cache));
    say!(
        serial,
        "part width={width} name={name} cache={cache} tflite_bytes={} input_bytes={} output_bytes={} graph_bytes={} \
         context_bytes={} arena_used={} arena_capacity={} operators={}\r\n",
        m.tflite_bytes,
        m.input_bytes,
        m.output_bytes,
        m.graph_bytes,
        m.context_bytes,
        m.arena_used,
        m.arena_capacity,
        m.operators
    )?;
    let mean_cycles_x100 = m.cycles_total * 100 / u64::from(RUNS);
    say!(
        serial,
        "time width={width} name={name} cache={cache} runs={RUNS} cycles_min={} cycles_mean={}.{:02} cycles_max={} cycles_first={} \
         us_min={} us_mean={} us_max={}\r\n",
        m.cycles_min,
        mean_cycles_x100 / 100,
        mean_cycles_x100 % 100,
        m.cycles_max,
        m.cycles_first,
        Microseconds(u64::from(m.cycles_min) * 100),
        Microseconds(mean_cycles_x100),
        Microseconds(u64::from(m.cycles_max) * 100),
    )?;
    let shown = m.output_bytes.min(MAX_OUTPUT);
    say!(
        serial,
        "output width={width} name={name} cache={cache} fnv1a={:08x},{:08x},{:08x},{:08x},{:08x} stable={} hex={}\r\n",
        m.checksums[0],
        m.checksums[1],
        m.checksums[2],
        m.checksums[3],
        m.checksums[4],
        u8::from(m.stable),
        Hex(&m.output[..shown])
    )?;
    for index in 0..m.operators.min(MAX_OPERATORS) {
        say!(
            serial,
            "operator width={width} name={name} cache={cache} index={index} kernel={} cycles={}\r\n",
            m.kernels[index],
            m.operator_cycles[index]
        )?;
    }
    Ok(())
}

/// Fill a tensor with input number `k` of a part.
///
/// The noise is xorshift32 (13, 17, 5). Its seed is `seed + k * 0x9E3779B9` (wrapping). The top
/// byte of each state, as a signed value `r`, gives the int8 input `zero_point + (r * A) >> 7`,
/// clamped to -128 ..= 127, with `A` = `AMPLITUDES[k]`. `host/scripts/board_benchmark.py` computes
/// the same bytes.
fn fill_input(bytes: &mut [u8], seed: u32, k: usize, zero_point: i32) {
    let mut state = seed.wrapping_add((k as u32).wrapping_mul(0x9E37_79B9));
    for byte in bytes {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let noise = i32::from((state >> 24) as u8 as i8);
        *byte = (zero_point + ((noise * AMPLITUDES[k]) >> 7)).clamp(-128, 127) as i8 as u8;
    }
}

/// FNV-1a, 32 bits, over the raw output bytes.
fn fnv1a(bytes: &[u8]) -> u32 {
    let mut hash = 0x811C_9DC5u32;
    for &byte in bytes {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

/// A time given in hundredths of CPU cycles, printed in microseconds with two decimals. At 64 MHz,
/// one microsecond is 64 cycles, so `x` hundredths of cycles are `x / 64` hundredths of microseconds.
struct Microseconds(u64);

impl fmt::Display for Microseconds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hundredths = self.0 / (u64::from(CLOCK_HZ) / 1_000_000);
        write!(f, "{}.{:02}", hundredths / 100, hundredths % 100)
    }
}

struct Hex<'a>(&'a [u8]);

impl fmt::Display for Hex<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Counts the CPU cycles of each operator with the DWT cycle counter.
struct Profiler {
    start: u32,
    cycles: [u32; MAX_OPERATORS],
}

impl Observer for Profiler {
    fn before(&mut self, _op: &OpInfo<'_>) -> ControlFlow<()> {
        self.start = DWT::cycle_count();
        ControlFlow::Continue(())
    }

    fn after(&mut self, op: &OpInfo<'_>, _result: &nanoglia::Result<()>) {
        let cycles = DWT::cycle_count().wrapping_sub(self.start);
        if let Some(slot) = self.cycles.get_mut(op.index()) {
            *slot = cycles;
        }
    }
}
