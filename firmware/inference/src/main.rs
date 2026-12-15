//! Inference firmware: one board detects a tap on the table and prints its zone of the 4 x 2 grid.
//!
//! The microphone and the IMU run continuously. For each tap, the firmware cuts the two windows,
//! computes the model inputs, runs the three int8 parts of the CNN with nanoglia (microphone encoder,
//! IMU encoder, head), and prints the zone over USB serial. The RGB LED shows the zone too. The module
//! `pipeline` holds all the signal processing: `host/inference-check` runs the same files on the PC.
//!
//! Tasks:
//!
//! - `capture_task` reads the microphone (PDM with two DMA buffers) and the IMU FIFO. It runs in an
//!   interrupt executor, so it preempts the inference: no sample is lost while a tap is classified.
//!   It sends the blocks through two channels;
//! - `main` (thread mode) receives the blocks, runs the pipeline and the inference;
//! - `serial_task` writes the lines to the host when a program has the port open;
//! - `led_task` shows the latest zone.
//!
//! Serial output, one line for each event:
//!
//! ```text
//! tap zone=5 col=1 row=1 p=93% level=52dB t=12.34s infer=143ms
//! double zone=5 col=1 row=1 p=96% level=50dB t=12.71s infer=142ms
//! dropped ImuTooLate
//! status selftest=ok cache=on adapt=on floor=-12.3dB imu=955.5Hz taps=12 lost_audio=0 lost_imu=0 arena=21504/32768
//! ```
//!
//! `double` is the second tap of a double tap: its zone comes from the mean of the probabilities of
//! the two taps. `status` comes every 5 s. `selftest` is the result of one stored tap at the start:
//! `ok` if the int8 output of the head equals the output of the LiteRT builtin kernels on the PC.
//! `adapt` tells if the taps still update the statistics of the standardisation (see `ADAPTATION`).
//!
//! LED: the colour is the column of the zone (red, green, blue, white from column 0 to column 3). The
//! LED is steady for row 0 and blinks for row 1. Green for 1 s at the start means that the self-test
//! passed and the IMU is ready. Steady red means a fault: the status line gives the cause.
#![no_std]
#![no_main]

// Each role uses a part of the pipeline, and `host/inference-check` uses all of it.
#[allow(dead_code)]
mod pipeline;

use board::lsm9ds1::{self, FifoStatus};
use board::sync::SyncClock;
use board::{Imu, Irqs, Line, UsbDriver};
use core::sync::atomic::{AtomicU32, Ordering};
use embassy_executor::{InterruptExecutor, Spawner};
use embassy_futures::join::join;
use embassy_futures::select::{select, select4, Either, Either4};
use embassy_nrf::gpio::{Level, Output, OutputDrive};
use embassy_nrf::interrupt;
use embassy_nrf::interrupt::{InterruptExt, Priority};
use embassy_nrf::pdm::{self, Frequency, OperationMode, Pdm, Ratio, SamplerState};
use embassy_nrf::twim::Twim;
use embassy_sync::blocking_mutex::raw::CriticalSectionRawMutex;
use embassy_sync::channel::Channel;
use embassy_sync::signal::Signal;
use embassy_time::{with_timeout, Duration, Instant, Ticker, Timer};
use embassy_usb::class::cdc_acm::{Receiver, Sender};
use embassy_usb::UsbDevice;
use nanoglia::{Arena, Encoding, Graph, Target};
use panic_halt as _;
use pipeline::capture::{Capture, Event, ImuSample, Tap};
#[cfg(not(feature = "pair-secondary"))]
use pipeline::decision::Fusion;
use pipeline::detect::DetectorOptions;
use pipeline::inputs::PRIOR_TAPS;
use pipeline::model::Classifier;
#[cfg(feature = "pair-main")]
use pipeline::model::{output_quantisation, probabilities};
use pipeline::pair::{LineBuffer, Message, MessageError};
#[cfg(feature = "pair-main")]
use pipeline::pair::{Matched, Matcher, OwnTap, PairHead, TimeStatistics};
use pipeline::shared::SyncPoint;
use pipeline::{AUDIO_RATE, ZONE_COLUMNS};
use static_cell::StaticCell;

/// The model bytes, 16-byte aligned like the TFLite converter expects.
#[repr(C, align(16))]
struct Aligned<T: ?Sized>(T);

#[cfg(all(feature = "pair-main", feature = "pair-secondary"))]
compile_error!("choose one role: `pair-main` or `pair-secondary`");

/// True for the two roles of the two-board firmware.
const PAIR: bool = cfg!(any(feature = "pair-main", feature = "pair-secondary"));

/// The parts of the single-board model, or of the two-board model for the two roles. The secondary
/// board also holds the head, which it does not run: the three roles then load the same parts.
#[cfg(not(any(feature = "pair-main", feature = "pair-secondary")))]
macro_rules! model {
    ($name:literal) => {
        include_bytes!(concat!("../models/", $name))
    };
}
#[cfg(any(feature = "pair-main", feature = "pair-secondary"))]
macro_rules! model {
    ($name:literal) => {
        include_bytes!(concat!("../models/pair/", $name))
    };
}

static AUDIO_ENCODER: &Aligned<[u8]> = &Aligned(*model!("audio_encoder.tflite"));
static IMU_ENCODER: &Aligned<[u8]> = &Aligned(*model!("imu_encoder.tflite"));
static HEAD: &Aligned<[u8]> = &Aligned(*model!("head.tflite"));

/// Memory for the three graphs and their execution contexts. `host/inference-check` prints the need
/// of the models on the PC (21.5 KB at width 1). The status line gives the use on the board.
const ARENA_BYTES: usize = 32 * 1024;
static mut MEMORY: [u8; ARENA_BYTES] = [0; ARENA_BYTES];

/// The role of the board: what it does with a tap, its statistics and its self-test.
#[cfg(not(any(feature = "pair-main", feature = "pair-secondary")))]
mod role {
    use super::pipeline::capture::Tap;
    use super::pipeline::inputs::Statistics;
    use super::pipeline::model::{Classifier, Error, SELF_TEST_BYTES};
    use super::pipeline::ZONES;
    use nanoglia::{Allocator, ExecutionContext};

    pub const NAME: &str = "single";
    pub const PRODUCT: &str = "touchwood inference";

    /// One training tap and the int8 output of the head for it on the LiteRT builtin kernels
    /// (`host/scripts/inference_parity.py --firmware-self-test` writes the two files).
    static WINDOWS: &[u8; SELF_TEST_BYTES] = include_bytes!("../models/self_test_windows.bin");
    static EXPECTED: &[u8; ZONES] = include_bytes!("../models/self_test_expected.bin");

    pub fn statistics(taps: f64) -> Statistics {
        Statistics::from_training(taps)
    }

    pub fn self_test<A: Allocator, B: Allocator>(
        classifier: &mut Classifier,
        tap: &mut Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
    ) -> Result<bool, Error> {
        let expected = EXPECTED.map(|byte| byte as i8);
        classifier.self_test(tap, WINDOWS, &expected, audio_encoder, imu_encoder, head)
    }
}

#[cfg(feature = "pair-secondary")]
mod role {
    use super::pipeline::capture::Tap;
    use super::pipeline::inputs::Statistics;
    use super::pipeline::model::{Classifier, Error};
    use super::pipeline::pair::{self, SELF_TEST_SECONDARY_BYTES};
    use nanoglia::{Allocator, ExecutionContext};

    pub const NAME: &str = "secondary";
    pub const PRODUCT: &str = "touchwood pair secondary";
    /// Index of this board in the board order of the model (A, B): the board at position A.
    pub const BOARD: usize = 0;

    /// One training tap of this board and the message that it must give
    /// (`host/scripts/pair_parity.py --firmware-self-test` writes the file).
    static STORED: &[u8; SELF_TEST_SECONDARY_BYTES] = include_bytes!("../models/pair/self_test_secondary.bin");

    pub fn statistics(taps: f64) -> Statistics {
        pair::training_statistics(BOARD, taps)
    }

    pub fn self_test<A: Allocator, B: Allocator>(
        classifier: &mut Classifier,
        tap: &mut Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        _head: &mut ExecutionContext<'_, '_, A, B>,
    ) -> Result<bool, Error> {
        pair::self_test_secondary(BOARD, classifier, tap, STORED, audio_encoder, imu_encoder)
    }
}

#[cfg(feature = "pair-main")]
mod role {
    use super::pipeline::capture::Tap;
    use super::pipeline::inputs::Statistics;
    use super::pipeline::model::{Classifier, Error};
    use super::pipeline::pair::{self, SELF_TEST_MAIN_BYTES};
    use nanoglia::{Allocator, ExecutionContext};

    pub const NAME: &str = "main";
    pub const PRODUCT: &str = "touchwood pair main";
    /// Index of this board in the board order of the model (A, B): the board at position B.
    pub const BOARD: usize = 1;

    /// One training tap of this board, the message of the secondary board for the same tap, their time
    /// difference and the int8 output of the head on the LiteRT builtin kernels
    /// (`host/scripts/pair_parity.py --firmware-self-test` writes the file).
    static STORED: &[u8; SELF_TEST_MAIN_BYTES] = include_bytes!("../models/pair/self_test_main.bin");

    pub fn statistics(taps: f64) -> Statistics {
        pair::training_statistics(BOARD, taps)
    }

    pub fn self_test<A: Allocator, B: Allocator>(
        classifier: &mut Classifier,
        tap: &mut Tap,
        audio_encoder: &mut ExecutionContext<'_, '_, A, B>,
        imu_encoder: &mut ExecutionContext<'_, '_, A, B>,
        head: &mut ExecutionContext<'_, '_, A, B>,
    ) -> Result<bool, Error> {
        pair::self_test_main(BOARD, classifier, tap, STORED, audio_encoder, imu_encoder, head)
    }
}

/// Which taps update the running statistics of the standardisation.
#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Adaptation {
    /// No tap: the statistics of the training taps stay.
    Never,
    /// The first taps after a reset, then the statistics stay.
    FirstTaps(u32),
    /// Every tap.
    Always,
}

/// The firmware has no rejection, so a false detection and many taps in one zone also move the
/// statistics. The default limits this: the first 64 classified taps adapt, then the statistics stay
/// until the next reset. Spread these taps over all the zones. Change this constant and build again
/// for another behaviour.
const ADAPTATION: Adaptation = Adaptation::FirstTaps(64);

fn adapts(taps: u32) -> bool {
    match ADAPTATION {
        Adaptation::Never => false,
        Adaptation::FirstTaps(limit) => taps < limit,
        Adaptation::Always => true,
    }
}

/// Microphone block period in microseconds.
const BLOCK_US: u32 = 16_000;

/// Samples per microphone block (16 ms at 16 kHz), as in the acquisition firmware.
const BLOCK: usize = 256;
/// IMU FIFO read period, as in the acquisition firmware. The FIFO fills in about 33 ms.
const IMU_PERIOD_MS: u64 = 10;
/// IMU samples per channel message. One FIFO read gives about 10 samples.
const IMU_BLOCK: usize = 12;
const STATUS_PERIOD: Duration = Duration::from_secs(5);

struct AudioBlock {
    sequence: u32,
    timestamp: u32,
    /// Hardware times of the block, for the shared clock of the two-board roles.
    sync: Option<SyncPoint>,
    samples: [i16; BLOCK],
}

struct ImuBlock {
    /// Board time when the FIFO level was read, on the last block of that read only.
    timestamp: Option<u32>,
    /// Samples were lost before this block.
    gap: bool,
    len: usize,
    samples: [ImuSample; IMU_BLOCK],
}

/// Blocks that wait for the pipeline. The channels hold about 0.5 s (microphone) and 0.6 s (IMU),
/// more than one inference. The capture never waits: when a channel is full, the block is lost and
/// counted.
static AUDIO: Channel<CriticalSectionRawMutex, AudioBlock, 32> = Channel::new();
static IMU: Channel<CriticalSectionRawMutex, ImuBlock, 64> = Channel::new();
static AUDIO_LOST: AtomicU32 = AtomicU32::new(0);
static IMU_LOST: AtomicU32 = AtomicU32::new(0);
/// Lines for the host. A line is lost when the channel is full.
static LINES: Channel<CriticalSectionRawMutex, Line, 8> = Channel::new();
static LED: Signal<CriticalSectionRawMutex, Indication> = Signal::new();
/// Messages of the other boards that the host copied to this board. Only the main board reads them.
static REMOTE: Channel<CriticalSectionRawMutex, Result<Message, MessageError>, 8> = Channel::new();

#[allow(dead_code)]
#[derive(Clone, Copy)]
enum Indication {
    Ready,
    Fault,
    Zone(usize),
    /// A secondary board sent the message of a tap.
    Sent,
}

static CAPTURE_EXECUTOR: InterruptExecutor = InterruptExecutor::new();

#[interrupt]
unsafe fn EGU1_SWI1() {
    CAPTURE_EXECUTOR.on_interrupt()
}

fn now_us() -> u32 {
    Instant::now().as_micros() as u32
}

/// Queue one line for the host.
macro_rules! say {
    ($($arg:tt)*) => {
        let _ = LINES.try_send(Line::format(format_args!($($arg)*)));
    };
}

#[embassy_executor::task]
async fn usb_task(mut device: UsbDevice<'static, UsbDriver>) -> ! {
    device.run().await
}

/// Write the queued lines while a program has the port open. Drop them otherwise, so the pipeline
/// also runs without a host.
#[embassy_executor::task]
async fn serial_task(mut sender: Sender<'static, UsbDriver>) -> ! {
    loop {
        // Reboot into the bootloader if the host opened the port at 1200 baud (`board::handle_bootloader_touch`).
        if sender.line_coding().data_rate() == 1200 {
            board::enter_bootloader();
        }
        let Ok(line) = with_timeout(Duration::from_millis(100), LINES.receive()).await else {
            continue;
        };
        if sender.dtr() {
            // A host that stops reading must not block the next lines for ever.
            let write = async {
                for chunk in line.as_bytes().chunks(64) {
                    if sender.write_packet(chunk).await.is_err() {
                        break;
                    }
                }
            };
            let _ = with_timeout(Duration::from_millis(200), write).await;
        }
    }
}

/// Read the bytes that the host sends, and queue the messages of the other boards. The host copies
/// the message lines of a secondary board to the main board (`host/scripts/pair_relay.py`).
#[embassy_executor::task]
async fn receive_task(mut receiver: Receiver<'static, UsbDriver>) -> ! {
    let mut lines = LineBuffer::new();
    let mut packet = [0u8; 64];
    loop {
        receiver.wait_connection().await;
        while let Ok(count) = receiver.read_packet(&mut packet).await {
            for &byte in &packet[..count] {
                if let Some(result) = lines.push(byte) {
                    let _ = REMOTE.try_send(result);
                }
            }
        }
    }
}

/// Show the latest indication on the RGB LED (active low).
#[embassy_executor::task]
async fn led_task(mut red: Output<'static>, mut green: Output<'static>, mut blue: Output<'static>) -> ! {
    let mut indication = LED.wait().await;
    loop {
        let (r, g, b, blink) = match indication {
            Indication::Ready => (false, true, false, false),
            Indication::Fault => (true, false, false, false),
            Indication::Sent => (true, true, true, false),
            Indication::Zone(zone) => {
                let blink = zone / ZONE_COLUMNS == 1;
                match zone % ZONE_COLUMNS {
                    0 => (true, false, false, blink),
                    1 => (false, true, false, blink),
                    2 => (false, false, true, blink),
                    _ => (true, true, true, blink),
                }
            }
        };
        let mut set = |on: bool| {
            red.set_level(Level::from(!(on && r)));
            green.set_level(Level::from(!(on && g)));
            blue.set_level(Level::from(!(on && b)));
        };
        let show = async {
            if blink {
                for _ in 0..4 {
                    set(true);
                    Timer::after_millis(70).await;
                    set(false);
                    Timer::after_millis(70).await;
                }
            } else {
                set(true);
                let milliseconds = match indication {
                    Indication::Zone(_) => 560,
                    Indication::Sent => 100,
                    _ => 1000,
                };
                Timer::after_millis(milliseconds).await;
            }
            // A fault stays on.
            if !matches!(indication, Indication::Fault) {
                set(false);
            }
        };
        indication = match select(LED.wait(), show).await {
            Either::First(next) => next,
            Either::Second(()) => LED.wait().await,
        };
    }
}

/// Read the microphone and the IMU for ever. This task runs in the interrupt executor.
#[embassy_executor::task]
async fn capture_task(mut pdm: Pdm<'static>, mut i2c: Twim<'static>, imu_ok: bool, mut clock: Option<SyncClock>) {
    let capture_audio = async {
        let mut buffers = [[0i16; BLOCK]; 2];
        let mut sequence: u32 = 0;
        // Callbacks, and buffers that the PDM overwrote before a callback.
        let mut callbacks: u32 = 0;
        let mut skipped: u32 = 0;
        let mut previous: Option<u32> = None;
        let _ = pdm
            .run_task_sampler(&mut buffers, |buffer| {
                // Read the hardware times first: they must not wait for the copy of the samples.
                let point = clock.as_mut().and_then(|clock| clock.block(callbacks));
                let timestamp = now_us();
                // A callback that comes more than half a block late means that the PDM overwrote
                // buffers: count them, and skip their sequence numbers so that `main` sees the gap.
                if let Some(previous) = previous {
                    let missed = (timestamp.wrapping_sub(previous) + BLOCK_US / 2) / BLOCK_US;
                    if missed > 1 {
                        AUDIO_LOST.fetch_add(missed - 1, Ordering::Relaxed);
                        sequence = sequence.wrapping_add(missed - 1);
                        skipped = skipped.wrapping_add(missed - 1);
                    }
                }
                previous = Some(timestamp);
                // The hardware counts every buffer end: its index shows a lost buffer that the
                // timestamps did not show.
                if let Some(point) = &point {
                    let lost = point.block.wrapping_sub(callbacks.wrapping_add(skipped));
                    if lost > 0 && lost < 1 << 31 {
                        AUDIO_LOST.fetch_add(lost, Ordering::Relaxed);
                        sequence = sequence.wrapping_add(lost);
                        skipped = skipped.wrapping_add(lost);
                    }
                }
                callbacks = callbacks.wrapping_add(1);
                let block = AudioBlock {
                    sequence,
                    timestamp,
                    sync: point.map(|point| SyncPoint {
                        end_ticks: point.end_ticks,
                        frame: point.frame,
                        sof_ticks: point.sof_ticks,
                    }),
                    samples: *buffer,
                };
                if AUDIO.try_send(block).is_err() {
                    AUDIO_LOST.fetch_add(1, Ordering::Relaxed);
                }
                sequence = sequence.wrapping_add(1);
                SamplerState::Sampled
            })
            .await;
    };

    let capture_imu = async {
        if !imu_ok {
            return;
        }
        let mut gap = false;
        let mut ticker = Ticker::every(Duration::from_millis(IMU_PERIOD_MS));
        loop {
            ticker.next().await;
            let Ok(FifoStatus { level, overrun }) = lsm9ds1::fifo_status(&mut i2c).await else {
                continue;
            };
            // The newest sample of the FIFO is 0 to about 1 ms older than this time.
            let timestamp = now_us();
            gap |= overrun;
            let mut remaining = level;
            while remaining > 0 {
                let mut block = ImuBlock {
                    timestamp: None,
                    gap,
                    len: 0,
                    samples: [[0; 6]; IMU_BLOCK],
                };
                let mut failed = false;
                while block.len < IMU_BLOCK && remaining > 0 {
                    match lsm9ds1::read_sample(&mut i2c).await {
                        Ok(sample) => block.samples[block.len] = sample,
                        Err(_) => {
                            failed = true;
                            break;
                        }
                    }
                    block.len += 1;
                    remaining -= 1;
                }
                if remaining == 0 && !failed {
                    block.timestamp = Some(timestamp);
                }
                gap = false;
                if block.len > 0 && IMU.try_send(block).is_err() {
                    IMU_LOST.fetch_add(1, Ordering::Relaxed);
                    gap = true;
                }
                if failed {
                    // The count of the samples of this read is not known: the next block starts again.
                    gap = true;
                    break;
                }
            }
        }
    };

    join(capture_audio, capture_imu).await;
}

#[embassy_executor::main]
async fn main(spawner: Spawner) {
    let p = board::init();
    // Flash instruction cache (`NVMC.ICACHECNF.CACHEEN`): off after a reset. `firmware/benchmark`
    // measures the inference with and without it.
    embassy_nrf::pac::NVMC.icachecnf().modify(|w| w.set_cacheen(true));
    // Complete the register write before the next instruction fetch.
    cortex_m::asm::dsb();
    cortex_m::asm::isb();
    let _power = board::power_up_sensors(p.P0_22, p.P1_00, p.P0_17).await;

    let (device, serial) = board::usb_serial(p.USBD, role::PRODUCT);
    let (sender, receiver) = serial.split();
    spawner.spawn(usb_task(device).unwrap());
    spawner.spawn(serial_task(sender).unwrap());
    spawner.spawn(receive_task(receiver).unwrap());
    spawner.spawn(
        led_task(
            Output::new(p.P0_24, Level::High, OutputDrive::Standard),
            Output::new(p.P0_16, Level::High, OutputDrive::Standard),
            Output::new(p.P0_06, Level::High, OutputDrive::Standard),
        )
        .unwrap(),
    );

    let mut i2c = board::internal_i2c(p.TWISPI0, p.P0_14, p.P0_15);
    let imu = board::detect_imu(&mut i2c).await;
    // Only the LSM9DS1 (Rev1) is supported, as in the acquisition firmware.
    let imu_ok = imu == Imu::Lsm9ds1 && lsm9ds1::start(&mut i2c).await.is_ok();

    // SAFETY: `main` runs once and is the only user of `MEMORY`.
    let arena = Arena::new(unsafe { &mut *core::ptr::addr_of_mut!(MEMORY) });
    let load = |model: &'static [u8]| Graph::load_in(&[model], Encoding::Autodetect, Target::Auto, &arena);
    let graphs = (load(&AUDIO_ENCODER.0), load(&IMU_ENCODER.0), load(&HEAD.0));
    let mut contexts = match &graphs {
        (Ok(audio), Ok(imu), Ok(head)) => audio.init_execution_context_in(&arena).and_then(|audio| {
            let imu = imu.init_execution_context_in(&arena)?;
            let head = head.init_execution_context_in(&arena)?;
            Ok((audio, imu, head))
        }),
        (Err(error), _, _) | (_, Err(error), _) | (_, _, Err(error)) => Err(*error),
    };

    static CAPTURE: StaticCell<Capture> = StaticCell::new();
    static CLASSIFIER: StaticCell<Classifier> = StaticCell::new();
    let capture = CAPTURE.init_with(|| Capture::new(DetectorOptions::DEFAULT));
    let classifier = CLASSIFIER.init_with(|| Classifier::new(role::statistics(PRIOR_TAPS)));

    // One stored tap through the parts of this role, before the capture starts.
    let self_test = match &mut contexts {
        Ok((audio_encoder, imu_encoder, head)) => {
            static TAP: StaticCell<Tap> = StaticCell::new();
            role::self_test(classifier, TAP.init_with(Tap::empty), audio_encoder, imu_encoder, head).unwrap_or(false)
        }
        Err(_) => false,
    };

    let config = pdm::Config {
        frequency: Frequency::_1280k, // 1.28 MHz / 80 = 16 kHz
        ratio: Ratio::Ratio80,
        operation_mode: OperationMode::Mono,
        ..Default::default()
    };
    let pdm = Pdm::new(p.PDM, Irqs, p.P0_26, p.P0_25, config);
    // Below the peripheral interrupts (priority 0), above thread mode, where the inference runs.
    interrupt::EGU1_SWI1.set_priority(Priority::P6);
    let capture_spawner = CAPTURE_EXECUTOR.start(interrupt::EGU1_SWI1);
    // The two-board roles need the hardware times of the microphone blocks and of the USB frames.
    // The timers and the PPI channels start before the microphone, to count its first buffer.
    let clock = PAIR.then(|| SyncClock::new(p.TIMER3, p.TIMER4, p.PPI_CH0, p.PPI_CH1));
    capture_spawner.spawn(capture_task(pdm, i2c, imu_ok, clock).unwrap());

    LED.signal(if self_test && imu_ok {
        Indication::Ready
    } else {
        Indication::Fault
    });

    // Taps that this board classified or encoded.
    let mut taps: u32 = 0;
    let mut next_sequence: Option<u32> = None;
    let mut held: Option<AudioBlock> = None;
    let mut status = Ticker::every(STATUS_PERIOD);
    #[cfg(not(feature = "pair-secondary"))]
    let mut fusion = Fusion::new();
    #[cfg(feature = "pair-main")]
    let mut pair = PairState {
        matcher: Matcher::new(role::BOARD),
        head: PairHead::new(TimeStatistics::from_training(PRIOR_TAPS)),
        pairs: 0,
        own_only: 0,
        remote_only: 0,
        bad_messages: 0,
        latest_encode_ms: 0,
    };
    loop {
        // One block for each turn, so a tap is classified before the next samples change its windows.
        // The IMU blocks go first: the IMU stream must be ahead of the microphone stream, so that the
        // capture finds the IMU window of a tap soon after it finishes the microphone window.
        let event = if let Ok(block) = IMU.try_receive() {
            push_imu(capture, &block)
        } else if let Some(block) = held.take() {
            let gap = if next_sequence.is_some_and(|expected| expected != block.sequence) {
                capture.audio_gap()
            } else {
                Event::None
            };
            next_sequence = Some(block.sequence.wrapping_add(1));
            // A gap forgets the pending tap, so the block itself cannot complete one.
            let event = capture.push_audio(&block.samples, block.timestamp, block.sync.as_ref());
            if gap == Event::None {
                event
            } else {
                gap
            }
        } else {
            match select4(AUDIO.receive(), IMU.receive(), status.next(), REMOTE.receive()).await {
                Either4::First(block) => {
                    held = Some(block);
                    Event::None
                }
                Either4::Second(block) => push_imu(capture, &block),
                Either4::Third(()) => {
                    match &contexts {
                        Err(error) => {
                            say!("model load failed: {error}\r\n");
                        }
                        Ok(_) if !imu_ok => {
                            say!("IMU {} not supported: no tap can be classified\r\n", imu.name());
                        }
                        Ok(_) => {}
                    }
                    say!(
                        "status selftest={} cache={} adapt={} floor={:.1}dB imu={:.1}Hz taps={taps} lost_audio={} lost_imu={} arena={}/{}\r\n",
                        if self_test { "ok" } else { "fail" },
                        if embassy_nrf::pac::NVMC.icachecnf().read().cacheen() { "on" } else { "off" },
                        if adapts(taps) { "on" } else { "frozen" },
                        capture.floor_db(),
                        capture.imu_rate(),
                        AUDIO_LOST.load(Ordering::Relaxed),
                        IMU_LOST.load(Ordering::Relaxed),
                        arena.used(),
                        arena.capacity()
                    );
                    if PAIR {
                        say!(
                            "role {} sync={} frame={:.2}ticks\r\n",
                            role::NAME,
                            if capture.shared_ready() { "on" } else { "off" },
                            capture.ticks_per_frame()
                        );
                    }
                    #[cfg(feature = "pair-main")]
                    say!(
                        "pairs={} own_only={} remote_only={} bad_messages={}\r\n",
                        pair.pairs,
                        pair.own_only,
                        pair.remote_only,
                        pair.bad_messages
                    );
                    Event::None
                }
                Either4::Fourth(message) => {
                    // Only the main board uses the messages of the other boards.
                    #[cfg(feature = "pair-main")]
                    match message {
                        Ok(message) => pair.matcher.push_remote(message, Instant::now().as_micros()),
                        Err(error) => {
                            pair.bad_messages += 1;
                            say!("bad message {error:?}\r\n");
                        }
                    }
                    #[cfg(not(feature = "pair-main"))]
                    let _ = message;
                    Event::None
                }
            }
        };
        match event {
            Event::None => {}
            Event::Dropped(reason) => {
                say!("dropped {reason:?}\r\n");
            }
            Event::Tap => {
                if let Ok((audio_encoder, imu_encoder, head)) = &mut contexts {
                    let tap = capture.tap();
                    let start = Instant::now();

                    // Single board: the three parts, then the decision.
                    #[cfg(not(any(feature = "pair-main", feature = "pair-secondary")))]
                    {
                        let result = classifier.classify(tap, audio_encoder, imu_encoder, head, adapts(taps));
                        let milliseconds = start.elapsed().as_millis();
                        match result {
                            Ok(probabilities) => {
                                taps += 1;
                                let decision = fusion.decide(tap.onset, &probabilities);
                                LED.signal(Indication::Zone(decision.zone));
                                say!(
                                    "{} zone={} col={} row={} p={:.0}% level={:.0}dB t={:.2}s infer={milliseconds}ms\r\n",
                                    if decision.double { "double" } else { "tap" },
                                    decision.zone,
                                    decision.zone % ZONE_COLUMNS,
                                    decision.zone / ZONE_COLUMNS,
                                    decision.confidence * 100.0,
                                    tap.level_db,
                                    tap.onset / f64::from(AUDIO_RATE),
                                );
                            }
                            Err(error) => {
                                say!("inference failed: {error}\r\n");
                            }
                        }
                    }

                    // Two boards: the two encoders. The secondary board sends the result. The main
                    // board keeps it until the message of the secondary board for the same tap comes.
                    #[cfg(any(feature = "pair-main", feature = "pair-secondary"))]
                    {
                        let _ = &head;
                        let result = classifier.encode(tap, audio_encoder, imu_encoder, adapts(taps));
                        let milliseconds = start.elapsed().as_millis();
                        match (result, tap.shared_onset) {
                            (Err(error), _) => {
                                say!("inference failed: {error}\r\n");
                            }
                            (Ok(_), None) => {
                                taps += 1;
                                say!("dropped NoSharedClock\r\n");
                            }
                            (Ok(embedding), Some(onset)) => {
                                #[cfg(feature = "pair-secondary")]
                                {
                                    let message = Message {
                                        board: role::BOARD as u8,
                                        counter: taps as u16,
                                        onset,
                                        level_db: tap.level_db.clamp(0.0, 255.0) as u8,
                                        embedding,
                                    };
                                    let line = message.line();
                                    say!("{}\r\n", core::str::from_utf8(&line).unwrap_or(""));
                                    say!(
                                        "sent counter={} level={:.0}dB t={:.2}s infer={milliseconds}ms\r\n",
                                        message.counter,
                                        tap.level_db,
                                        tap.onset / f64::from(AUDIO_RATE),
                                    );
                                    LED.signal(Indication::Sent);
                                }
                                #[cfg(feature = "pair-main")]
                                {
                                    pair.latest_encode_ms = milliseconds as u32;
                                    let own = OwnTap {
                                        onset,
                                        onset_sample: tap.onset,
                                        level_db: tap.level_db,
                                        embedding,
                                    };
                                    pair.matcher.push_own(own, Instant::now().as_micros());
                                }
                                taps += 1;
                            }
                        }
                    }
                }
            }
        }

        // Main board: the taps that both boards heard get a zone. A tap of one board alone is reported.
        #[cfg(feature = "pair-main")]
        while let Some(matched) = pair.matcher.poll(Instant::now().as_micros()) {
            let Ok((audio_encoder, imu_encoder, head)) = &mut contexts else {
                break;
            };
            match matched {
                Matched::OwnOnly(own) => {
                    pair.own_only += 1;
                    say!(
                        "single board={} level={:.0}dB t={:.2}s\r\n",
                        role::BOARD,
                        own.level_db,
                        own.onset_sample / f64::from(AUDIO_RATE)
                    );
                }
                Matched::RemoteOnly(message) => {
                    pair.remote_only += 1;
                    say!("single board={} level={}dB counter={}\r\n", message.board, message.level_db, message.counter);
                }
                Matched::Tap {
                    own,
                    messages,
                    differences_ms,
                } => {
                    let start = Instant::now();
                    let embeddings =
                        core::array::from_fn(|board| messages[board].map_or(own.embedding, |message| message.embedding));
                    let result = output_quantisation(audio_encoder).and_then(|audio| {
                        let imu = output_quantisation(imu_encoder)?;
                        let steps =
                            pair.head.classify(&embeddings, &differences_ms, audio, imu, head, adapts(pair.pairs))?;
                        probabilities(head, &steps)
                    });
                    let milliseconds = pair.latest_encode_ms + start.elapsed().as_millis() as u32;
                    match result {
                        Ok(probabilities) => {
                            pair.pairs += 1;
                            let decision = fusion.decide(own.onset_sample, &probabilities);
                            LED.signal(Indication::Zone(decision.zone));
                            say!(
                                "{} zone={} col={} row={} p={:.0}% dt={:+.2}ms level={:.0}dB t={:.2}s infer={milliseconds}ms\r\n",
                                if decision.double { "double" } else { "tap" },
                                decision.zone,
                                decision.zone % ZONE_COLUMNS,
                                decision.zone / ZONE_COLUMNS,
                                decision.confidence * 100.0,
                                differences_ms[0],
                                own.level_db,
                                own.onset_sample / f64::from(AUDIO_RATE),
                            );
                        }
                        Err(error) => {
                            say!("inference failed: {error}\r\n");
                        }
                    }
                }
            }
        }
    }
}

/// State of the main board of the two-board firmware.
#[cfg(feature = "pair-main")]
struct PairState {
    matcher: Matcher,
    head: PairHead,
    /// Taps that both boards heard.
    pairs: u32,
    /// Taps that only this board, or only the other board, heard.
    own_only: u32,
    remote_only: u32,
    /// Message lines that did not decode.
    bad_messages: u32,
    /// Time of the two encoders for the latest tap of this board, in milliseconds.
    latest_encode_ms: u32,
}

fn push_imu(capture: &mut Capture, block: &ImuBlock) -> Event {
    // A gap forgets the pending tap, so the samples of the block cannot complete one.
    let gap = if block.gap { capture.imu_gap() } else { Event::None };
    let event = capture.push_imu(&block.samples[..block.len], block.timestamp);
    if gap == Event::None {
        event
    } else {
        gap
    }
}
