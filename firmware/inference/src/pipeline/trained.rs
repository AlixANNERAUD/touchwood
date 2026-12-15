//! Statistics of the training taps. `host/scripts/train_single_board.py` writes this file.
//!
//! Board B, session 20261208_table1_s2, 1665 taps, width 1, seed 0.
//! Channels: the 6 IMU axes in raw LSB (accelerometer X, Y, Z, gyroscope X, Y, Z), then the
//! log-energy of the microphone window.

pub const TRAINING_MEAN: [f64; 7] = [
    -47.46929129129129,
    153.82320120120121,
    -8379.078,
    26.639663663663665,
    32.76571771771772,
    48.37056456456457,
    0.8667267315380566,
];
pub const TRAINING_VARIANCE: [f64; 7] = [
    507016.02357949986,
    243044.87277221653,
    2214171.116096199,
    3546.1188183852855,
    15111.934733433844,
    123.89405127284662,
    0.0023065375851868035,
];
