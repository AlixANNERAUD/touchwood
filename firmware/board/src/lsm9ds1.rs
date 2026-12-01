//! LSM9DS1 accelerometer and gyroscope (Rev1 boards), read through its FIFO.
//!
//! Configuration: both sensors at 952 Hz, accelerometer ±4 g, gyroscope ±500 dps, FIFO in
//! continuous mode. The FIFO holds 32 samples (about 33 ms at 952 Hz): read it more often
//! than that, or the oldest samples are overwritten and `FIFO_SRC.OVRN` is set.
//!
//! The magnetometer (separate I2C address 0x1E) is not used.

use embassy_nrf::twim::{self, Twim};
use embassy_time::Timer;

/// I2C address of the accelerometer and gyroscope.
pub const ADDRESS: u8 = 0x6B;

/// Output data rate of both sensors, in Hz.
pub const SAMPLE_RATE: u32 = 952;
/// Accelerometer full scale, in g. One LSB is 0.122 mg.
pub const ACCEL_RANGE_G: u32 = 4;
/// Gyroscope full scale, in degrees per second. One LSB is 17.5 mdps.
pub const GYRO_RANGE_DPS: u32 = 500;
/// FIFO depth, in samples.
pub const FIFO_DEPTH: usize = 32;

const CTRL_REG1_G: u8 = 0x10;
const OUT_X_L_G: u8 = 0x18;
const CTRL_REG6_XL: u8 = 0x20;
const CTRL_REG8: u8 = 0x22;
const CTRL_REG9: u8 = 0x23;
const OUT_X_L_XL: u8 = 0x28;
const FIFO_CTRL: u8 = 0x2E;
const FIFO_SRC: u8 = 0x2F;

/// One sample: accelerometer X, Y, Z, then gyroscope X, Y, Z, in raw LSB.
pub type Sample = [i16; 6];

/// State of the FIFO, from `FIFO_SRC`.
#[derive(Clone, Copy)]
pub struct FifoStatus {
    /// Unread samples (0 to 32).
    pub level: usize,
    /// Samples were overwritten since the last read.
    pub overrun: bool,
}

async fn write(i2c: &mut Twim<'static>, reg: u8, value: u8) -> Result<(), twim::Error> {
    i2c.write(ADDRESS, &[reg, value]).await
}

/// Reset the sensor and start the FIFO in continuous mode.
pub async fn start(i2c: &mut Twim<'static>) -> Result<(), twim::Error> {
    write(i2c, CTRL_REG8, 0x05).await?; // SW_RESET, IF_ADD_INC
    Timer::after_millis(10).await;
    write(i2c, CTRL_REG8, 0x44).await?; // BDU (no mixed high/low bytes), IF_ADD_INC
    write(i2c, CTRL_REG1_G, 0b110_01_0_11).await?; // 952 Hz, 500 dps, widest gyroscope bandwidth
    write(i2c, CTRL_REG6_XL, 0b110_10_0_00).await?; // 952 Hz, ±4 g, anti-aliasing filter set by the data rate
    write(i2c, CTRL_REG9, 0x02).await?; // FIFO_EN
    write(i2c, FIFO_CTRL, 0x00).await?; // bypass mode: empties the FIFO
    write(i2c, FIFO_CTRL, 0xC0).await // continuous mode
}

pub async fn fifo_status(i2c: &mut Twim<'static>) -> Result<FifoStatus, twim::Error> {
    let mut src = [0u8; 1];
    i2c.write_read(ADDRESS, &[FIFO_SRC], &mut src).await?;
    Ok(FifoStatus {
        level: (src[0] & 0x3F) as usize,
        overrun: src[0] & 0x40 != 0,
    })
}

/// Read the oldest FIFO sample: the gyroscope registers, then the accelerometer registers.
pub async fn read_sample(i2c: &mut Twim<'static>) -> Result<Sample, twim::Error> {
    let mut gyro = [0u8; 6];
    let mut accel = [0u8; 6];
    i2c.write_read(ADDRESS, &[OUT_X_L_G], &mut gyro).await?;
    i2c.write_read(ADDRESS, &[OUT_X_L_XL], &mut accel).await?;
    let axis = |b: &[u8; 6], i: usize| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    Ok([
        axis(&accel, 0),
        axis(&accel, 1),
        axis(&accel, 2),
        axis(&gyro, 0),
        axis(&gyro, 1),
        axis(&gyro, 2),
    ])
}

/// FIFO levels before a read, after the gyroscope registers and after the accelerometer
/// registers. `[n, n, n - 1]` means that one sample leaves the FIFO only after both sets of
/// registers are read, which [`read_sample`] assumes. A new sample can arrive during the
/// test (one every 1.05 ms) and add 1 to a later value.
pub async fn fifo_self_test(i2c: &mut Twim<'static>) -> Result<[usize; 3], twim::Error> {
    Timer::after_millis(20).await;
    let before = fifo_status(i2c).await?.level;
    let mut buf = [0u8; 6];
    i2c.write_read(ADDRESS, &[OUT_X_L_G], &mut buf).await?;
    let after_gyro = fifo_status(i2c).await?.level;
    i2c.write_read(ADDRESS, &[OUT_X_L_XL], &mut buf).await?;
    let after_accel = fifo_status(i2c).await?.level;
    Ok([before, after_gyro, after_accel])
}
