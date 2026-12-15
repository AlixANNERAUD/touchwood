//! Data-collection firmware: streams the PDM microphone and the IMU continuously over USB serial.
//!
//! Wire format (little-endian), one frame per message:
//!
//! | offset | size | field                                                       |
//! |--------|------|-------------------------------------------------------------|
//! | 0      | 2    | magic `A5 5A`                                               |
//! | 2      | 1    | type: `0` = info (ASCII), `1` = audio, `2` = IMU, `3` = sync |
//! | 3      | 1    | flags: bit 0 = IMU FIFO overrun before this frame           |
//! | 4      | 4    | sequence number (`u32`), see below                          |
//! | 8      | 2    | payload length in bytes (`u16`)                             |
//! | 10     | n    | payload                                                     |
//!
//! Payloads:
//!
//! - info: ASCII `key=value` pairs separated by `; `.
//! - audio: `u32` timestamp, then 256 `i16` PCM samples at 16 kHz. The sequence number
//!   counts blocks.
//! - IMU: `u32` timestamp, then 1 to 32 samples of 6 `i16` (accelerometer X, Y, Z, then
//!   gyroscope X, Y, Z, raw LSB) at 952 Hz. The sequence number is the index of the first
//!   sample of the frame.
//! - sync: sent right after the audio frame of the same block, with the same sequence number.
//!   The payload is 14 bytes: the hardware block index (`u32`), the ticks of the 16 MHz
//!   hardware timer when the PDM finished the buffer of the block (`u32`), the USB frame number
//!   of the latest start-of-frame (SOF) packet (`u16`, 11 bits used), and the ticks of the same
//!   timer when this packet arrived (`u32`). The hardware block index is the number of buffers
//!   that the PDM finished before this one. It equals the sequence number of the frame, plus
//!   the buffers that a PDM overrun lost without a gap in the sequence numbers. See `board::sync`.
//!   A block has no sync frame if its times are not reliable.
//!
//! Timestamps are in microseconds of the board clock (wraps after ~71 minutes). They give the
//! end of the frame: when the audio block was complete, or when the IMU FIFO level was read
//! (the newest IMU sample is 0 to ~1 ms older). Both streams
//! share this clock, which aligns audio and IMU. A linear fit of timestamp against sample index
//! removes the jitter.
//!
//! Sequence numbers are assigned at capture time, so a gap on the host side means frames were
//! dropped (USB not keeping up). Samples lost to an IMU FIFO overrun do not create a gap: the
//! overrun flag reports them.
//!
//! A session starts when the host opens the port (DTR set) and ends when it closes it
//! (DTR cleared). Each session starts with an info frame. USB enumeration alone does not
//! start a session: a port prober such as ModemManager would otherwise get the info frame.
#![no_std]
#![no_main]


use board::lsm9ds1::{self, FifoStatus, Sample, FIFO_DEPTH};
use board::{Imu, Irqs, UsbDriver};
use embassy_executor::Spawner;
use embassy_futures::join::join3;
use embassy_futures::select::{select, Either};
use embassy_nrf::pdm::{self, Frequency, OperationMode, Pdm, Ratio, SamplerState};
use embassy_sync::blocking_mutex::raw::CriticalSectionRawMutex;
use embassy_sync::channel::Channel;
use embassy_time::{Duration, Instant, Ticker, Timer};
use embassy_usb::class::cdc_acm::Sender;
use embassy_usb::driver::EndpointError;
use embassy_usb::UsbDevice;
use panic_halt as _;
use board::sync::{SyncClock, SyncPoint};

/// Samples per audio block (16 ms at 16 kHz).
const BLOCK: usize = 256;
const SAMPLE_RATE: u32 = 16_000;
const HEADER: usize = 10;
const TIMESTAMP: usize = 4;
const TYPE_INFO: u8 = 0;
const TYPE_AUDIO: u8 = 1;
const TYPE_IMU: u8 = 2;
const TYPE_SYNC: u8 = 3;
/// Sync payload: hardware block index, end ticks, USB frame number, SOF ticks.
const SYNC_LEN: usize = 4 + 4 + 2 + 4;
const FLAG_OVERRUN: u8 = 0x01;
/// IMU FIFO read period. The FIFO fills in ~33 ms, so this leaves a margin for USB stalls.
const IMU_PERIOD_MS: u64 = 10;

struct AudioBlock {
    seq: u32,
    timestamp: u32,
    sync: Option<SyncPoint>,
    samples: [i16; BLOCK],
}

struct ImuBlock {
    seq: u32,
    timestamp: u32,
    overrun: bool,
    len: usize,
    samples: [Sample; FIFO_DEPTH],
}

/// Captured frames waiting to be sent. Capture never waits for the sender: when a channel is
/// full, the frame is dropped and its sequence number is skipped.
static AUDIO: Channel<CriticalSectionRawMutex, AudioBlock, 8> = Channel::new();
static IMU: Channel<CriticalSectionRawMutex, ImuBlock, 8> = Channel::new();

#[embassy_executor::task]
async fn usb_task(mut device: UsbDevice<'static, UsbDriver>) -> ! {
    device.run().await
}

fn now_us() -> u32 {
    Instant::now().as_micros() as u32
}

#[embassy_executor::main]
async fn main(spawner: Spawner) {
    let p = board::init();
    let _power = board::power_up_sensors(p.P0_22, p.P1_00, p.P0_17).await;

    let mut i2c = board::internal_i2c(p.TWISPI0, p.P0_14, p.P0_15);
    let imu = board::detect_imu(&mut i2c).await;
    // Only the LSM9DS1 (Rev1) is supported; other boards stream audio only.
    let mut imu_ok = imu == Imu::Lsm9ds1 && lsm9ds1::start(&mut i2c).await.is_ok();
    let fifo_test = if imu_ok {
        lsm9ds1::fifo_self_test(&mut i2c).await.ok()
    } else {
        None
    };
    imu_ok &= fifo_test.is_some();

    let (device, serial) = board::usb_serial(p.USBD, "touchwood acquisition");
    spawner.spawn(usb_task(device).unwrap());

    let config = pdm::Config {
        frequency: Frequency::_1280k, // 1.28 MHz / 80 = 16 kHz
        ratio: Ratio::Ratio80,
        operation_mode: OperationMode::Mono,
        ..Default::default()
    };
    let mut pdm = Pdm::new(p.PDM, Irqs, p.P0_26, p.P0_25, config);

    // The timers and the PPI channels start before the microphone, to count its first buffer.
    let mut clock = SyncClock::new(p.TIMER3, p.TIMER4, p.PPI_CH0, p.PPI_CH1);
    let capture_audio = async {
        let mut bufs = [[0i16; BLOCK]; 2];
        let mut seq: u32 = 0;
        let _ = pdm
            .run_task_sampler(&mut bufs, |buf| {
                // Read the hardware times first: they must not wait for the copy of the samples.
                let sync = clock.block(seq);
                let _ = AUDIO.try_send(AudioBlock {
                    seq,
                    timestamp: now_us(),
                    sync,
                    samples: *buf,
                });
                seq = seq.wrapping_add(1);
                SamplerState::Sampled
            })
            .await;
    };

    let capture_imu = async {
        if !imu_ok {
            return;
        }
        let mut seq: u32 = 0;
        let mut ticker = Ticker::every(Duration::from_millis(IMU_PERIOD_MS));
        loop {
            ticker.next().await;
            let Ok(FifoStatus { level, overrun }) = lsm9ds1::fifo_status(&mut i2c).await else {
                continue;
            };
            let timestamp = now_us();
            let mut block = ImuBlock {
                seq,
                timestamp,
                overrun,
                len: 0,
                samples: [[0; 6]; FIFO_DEPTH],
            };
            for slot in block.samples.iter_mut().take(level) {
                match lsm9ds1::read_sample(&mut i2c).await {
                    Ok(sample) => *slot = sample,
                    Err(_) => break,
                }
                block.len += 1;
            }
            if block.len > 0 {
                seq = seq.wrapping_add(block.len as u32);
                let _ = IMU.try_send(block);
            }
        }
    };

    // Send: one session per opening of the port by the host. The sender and the DTR
    // monitor are split, because a write blocks while the port is closed: the host does
    // not read the endpoint then, so only a DTR change can end the session.
    let (mut tx, _rx, control) = serial.split_with_control();
    let send = async {
        loop {
            tx.wait_connection().await;
            while !tx.dtr() {
                check_bootloader_touch(&tx);
                Timer::after_millis(10).await;
            }
            AUDIO.clear();
            IMU.clear();
            let closed = async {
                while control.dtr() {
                    control.control_changed().await;
                }
            };
            // A write error (USB reset or unplug) also ends the session.
            let _ = select(session(&mut tx, imu, imu_ok, fifo_test), closed).await;
        }
    };

    join3(capture_audio, capture_imu, send).await;
}

type Tx = Sender<'static, UsbDriver>;

/// Reboot into the Arduino bootloader if the host opened the port at 1200 baud,
/// so `bossac` can flash without a double tap on reset.
fn check_bootloader_touch(tx: &Tx) {
    if tx.line_coding().data_rate() == 1200 {
        board::enter_bootloader();
    }
}

/// Write a buffer of any length as a sequence of 64-byte USB packets.
async fn write_all(tx: &mut Tx, data: &[u8]) -> Result<(), EndpointError> {
    for chunk in data.chunks(64) {
        tx.write_packet(chunk).await?;
    }
    Ok(())
}

/// Info frame, then audio and IMU frames until a write fails.
async fn session(tx: &mut Tx, imu: Imu, imu_ok: bool, fifo_test: Option<[usize; 3]>) -> Result<(), EndpointError> {
    send_info(tx, imu, imu_ok, fifo_test).await?;
    loop {
        match select(AUDIO.receive(), IMU.receive()).await {
            Either::First(block) => send_audio(tx, &block).await?,
            Either::Second(block) => send_imu(tx, &block).await?,
        }
    }
}

async fn send_info(tx: &mut Tx, imu: Imu, imu_ok: bool, fifo_test: Option<[usize; 3]>) -> Result<(), EndpointError> {
    let mut text = Buf::<192>::new();
    let _ = core::fmt::write(
        &mut text,
        format_args!(
            "touchwood acquisition v1; id={:016x}; fs={SAMPLE_RATE}; block={BLOCK}; imu={}",
            board::device_id(),
            imu.name()
        ),
    );
    if imu_ok {
        let [a, b, c] = fifo_test.unwrap_or_default();
        let _ = core::fmt::write(
            &mut text,
            format_args!(
                "; imu_fs={}; accel_range_g={}; gyro_range_dps={}; fifo_test={a},{b},{c}",
                lsm9ds1::SAMPLE_RATE,
                lsm9ds1::ACCEL_RANGE_G,
                lsm9ds1::GYRO_RANGE_DPS,
            ),
        );
    } else {
        let _ = core::fmt::write(&mut text, format_args!("; imu_fs=0"));
    }
    let mut frame = [0u8; HEADER + 192];
    encode_header(&mut frame, TYPE_INFO, 0, 0, text.len);
    frame[HEADER..HEADER + text.len].copy_from_slice(&text.data[..text.len]);
    write_all(tx, &frame[..HEADER + text.len]).await
}

async fn send_audio(tx: &mut Tx, block: &AudioBlock) -> Result<(), EndpointError> {
    check_bootloader_touch(tx);
    const LEN: usize = TIMESTAMP + 2 * BLOCK;
    let mut frame = [0u8; HEADER + LEN];
    encode_header(&mut frame, TYPE_AUDIO, 0, block.seq, LEN);
    frame[HEADER..HEADER + TIMESTAMP].copy_from_slice(&block.timestamp.to_le_bytes());
    for (out, s) in frame[HEADER + TIMESTAMP..].chunks_exact_mut(2).zip(block.samples.iter()) {
        out.copy_from_slice(&s.to_le_bytes());
    }
    write_all(tx, &frame).await?;
    if let Some(point) = block.sync {
        send_sync(tx, block.seq, &point).await?;
    }
    Ok(())
}

async fn send_sync(tx: &mut Tx, seq: u32, point: &SyncPoint) -> Result<(), EndpointError> {
    let mut frame = [0u8; HEADER + SYNC_LEN];
    encode_header(&mut frame, TYPE_SYNC, 0, seq, SYNC_LEN);
    let payload = &mut frame[HEADER..];
    payload[0..4].copy_from_slice(&point.block.to_le_bytes());
    payload[4..8].copy_from_slice(&point.end_ticks.to_le_bytes());
    payload[8..10].copy_from_slice(&point.frame.to_le_bytes());
    payload[10..14].copy_from_slice(&point.sof_ticks.to_le_bytes());
    write_all(tx, &frame).await
}

async fn send_imu(tx: &mut Tx, block: &ImuBlock) -> Result<(), EndpointError> {
    let len = TIMESTAMP + 12 * block.len;
    let mut frame = [0u8; HEADER + TIMESTAMP + 12 * FIFO_DEPTH];
    let flags = if block.overrun { FLAG_OVERRUN } else { 0 };
    encode_header(&mut frame, TYPE_IMU, flags, block.seq, len);
    frame[HEADER..HEADER + TIMESTAMP].copy_from_slice(&block.timestamp.to_le_bytes());
    let values = block.samples[..block.len].iter().flatten();
    for (out, v) in frame[HEADER + TIMESTAMP..HEADER + len].chunks_exact_mut(2).zip(values) {
        out.copy_from_slice(&v.to_le_bytes());
    }
    write_all(tx, &frame[..HEADER + len]).await
}

fn encode_header(frame: &mut [u8], kind: u8, flags: u8, seq: u32, len: usize) {
    frame[0] = 0xA5;
    frame[1] = 0x5A;
    frame[2] = kind;
    frame[3] = flags;
    frame[4..8].copy_from_slice(&seq.to_le_bytes());
    frame[8..10].copy_from_slice(&(len as u16).to_le_bytes());
}

/// Tiny fixed-capacity `fmt::Write` buffer (no allocator on the MCU).
struct Buf<const N: usize> {
    data: [u8; N],
    len: usize,
}

impl<const N: usize> Buf<N> {
    fn new() -> Self {
        Self { data: [0; N], len: 0 }
    }
}

impl<const N: usize> core::fmt::Write for Buf<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let n = bytes.len().min(N - self.len);
        self.data[self.len..self.len + n].copy_from_slice(&bytes[..n]);
        self.len += n;
        Ok(())
    }
}
