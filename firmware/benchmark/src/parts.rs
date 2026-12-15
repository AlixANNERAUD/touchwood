/// Inputs of each part for the checksums. `AMPLITUDES` gives the size of the noise of each one.
pub const INPUTS: usize = 5;
/// Noise of each input, in int8 steps around the zero point of the input tensor (128 is the full range).
const AMPLITUDES: [i32; INPUTS] = [8, 16, 32, 64, 128];
/// The model bytes, 16-byte aligned like the TFLite converter expects.
#[repr(C, align(16))]
pub struct Aligned<T: ?Sized>(pub T);

/// One part of the CNN at one width.
pub struct Part {
    pub width: u8,
    pub name: &'static str,
    pub model: &'static Aligned<[u8]>,
    /// Seed of the input generator, the same in the host script.
    pub seed: u32,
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

pub static PARTS: [Part; 6] = [
    part!(1, "audio_encoder", AUDIO_SEED),
    part!(1, "imu_encoder", IMU_SEED),
    part!(1, "head", HEAD_SEED),
    part!(2, "audio_encoder", AUDIO_SEED),
    part!(2, "imu_encoder", IMU_SEED),
    part!(2, "head", HEAD_SEED),
];

/// Fill a tensor with input number `k` of a part.
///
/// The noise is xorshift32 (13, 17, 5). Its seed is `seed + k * 0x9E3779B9` (wrapping). The top
/// byte of each state, as a signed value `r`, gives the int8 input `zero_point + (r * A) >> 7`,
/// clamped to -128 ..= 127, with `A` = `AMPLITUDES[k]`. `host/scripts/board_benchmark.py` computes
/// the same bytes.
pub fn fill_input(bytes: &mut [u8], seed: u32, k: usize, zero_point: i32) {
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
pub fn fnv1a(bytes: &[u8]) -> u32 {
    let mut hash = 0x811C_9DC5u32;
    for &byte in bytes {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}
