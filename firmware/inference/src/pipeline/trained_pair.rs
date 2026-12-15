//! Statistics of the training taps. `host/scripts/train_single_board.py` writes this file.
//!
//! Boards AB, session 20261208_table1_s2, 1665 taps, width 1, seed 0.
//! Channels: the 6 IMU axes in raw LSB (accelerometer X, Y, Z, gyroscope X, Y, Z), then the
//! log-energy of the microphone window.
//! One row for each board, in the order of the model: A, B. The time difference is the
//! onset of each later board minus the onset of the first board on the shared clock, in milliseconds.

pub const BOARDS: usize = 2;
pub const TRAINING_MEAN: [[f64; 7]; BOARDS] = [
    [
        28.26514114114114,
        -315.890984984985,
        -8651.145801801802,
        22.39321921921922,
        8.759921921921922,
        164.5197957957958,
        0.8613308266118482,
    ],
    [
        -47.46929129129129,
        153.82320120120121,
        -8379.078,
        26.639663663663665,
        32.76571771771772,
        48.37056456456457,
        0.8667267315380566,
    ],
];
pub const TRAINING_VARIANCE: [[f64; 7]; BOARDS] = [
    [
        502392.9533157939,
        271836.19919681584,
        5831414.997444602,
        4131.298189456455,
        28803.540879031712,
        546.000815333646,
        0.00245431490438821,
    ],
    [
        507016.02357949986,
        243044.87277221653,
        2214171.116096199,
        3546.1188183852855,
        15111.934733433844,
        123.89405127284662,
        0.0023065375851868035,
    ],
];
pub const TIME_MEAN: [f64; BOARDS - 1] = [
    0.15452763408509962,
];
pub const TIME_VARIANCE: [f64; BOARDS - 1] = [
    1.2289439469355867,
];
