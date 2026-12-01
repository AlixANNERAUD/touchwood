# gesture: TP 5 with Rust and nanoglia

A TP is a practical work session of the course. TP 5 deploys the TP 2 gesture classifier on the Nano 33 BLE Sense. The TP uses the Arduino IDE (integrated development environment) and MicroTFLite.
This crate does the same with Embassy and [nanoglia](https://github.com/AlixANNERAUD/nanoglia), to test the
whole Rust stack on a real model.

| TP (Arduino / MicroTFLite) | Here |
|---|---|
| `gesture_model.h` (C array, `alignas(16)`) | `models/gesture_model.tflite`, embedded with `include_bytes!` in a 16-byte aligned static |
| `test_windows.h` | `src/test_windows.rs`, which also carries `WINDOW` and the class order |
| Colab code of §2.1 and §2.2 | `host/scripts/tp5_gesture.py` (also prints the reference probabilities) |
| `tensorArena[kTensorArenaSize]` | `static mut MEMORY` given to a nanoglia `Arena` (18 KB) |
| `ModelInit` | `Graph::load_in` + `init_execution_context_in` |
| `ModelPrint*` | printed on connection: operators and kernels, input / output dimensions, type, scale, zero point, arena used |
| `ModelSetInput(x, i)` | `classify()`: quantizes the float window with the input scale and zero point (rounding like `np.round`) |
| `ModelRunInference` | `ctx.compute_with()` in `classify_with()` (the observer of `classify()` does nothing) |
| `ModelGetOutput(j)` | `classify()`: dequantized probabilities |
| `Arduino_LSM9DS1` | `mod lsm9ds1`: gyroscope set up like `IMU.begin()` (119 Hz, ±2000 dps), values in dps |
| `micros()` sampling loop | `Ticker`, one row every 2.37 ms (see below) |

## Data: gyroscope, about 422 rows/s

The recordings (`host/data/tp2/*.txt`) are **not** what TP 2 and TP 5 describe (accelerometer in g at 100 Hz):

- values move in steps of **0.061 = 2000 / 32768**: the LSM9DS1 **gyroscope** at ±2000 dps (`IMU.readGyroscope`).
  The accelerometer at ±4 g would step by 0.00012 g, and at rest it would read about 1 g (gravity); `idle` averages
  (0.05, −0.38, 0.55);
- each value is repeated **3 or 4 rows** (3.55 on average): the logger printed about 422 rows/s from a sensor at 119 Hz
  (100 Hz rows would need a 28 Hz sensor, which the LSM9DS1 does not offer). One gesture cycle is about 500 rows (about 1.2 s).

So a "200-sample, 2 s" window of TP 2 is really about 0.47 s. To feed the model what it was trained on, the firmware
reads the gyroscope output every 2.37 ms, new measurement or not, like the logger did.

## Model

`tp5_gesture.py` retrains the TP 2 notebook as written, from the four `.txt` files: rows with missing values
dropped (one corrupted line in `idle`), windows of 200 rows with 50 % overlap, chronological 70 / 10 / 20 % split
of each recording (1371 / 190 / 387 windows), classes `idle, side, forward, up_down`, the notebook's CNN (convolutional
neural network: Conv2D 3×1 ×2, max pooling, dense 32), int8 with int8 input / output. Seeded, so the numbers below are
reproducible; they are close to the notebook's (float 95.4 %, int8 92.0 %), not identical.

| | Accuracy (test) | Size |
|---|---|---|
| float (Keras) | 96.4 % | |
| int8, calibrated on `X_tr[:200]` as in TP 2 (idle windows only), **kept** | 89.4 % (val 92.1 %) | 79.9 KB |
| int8, calibrated on 200 windows of all classes | 84.0 % (val 82.1 %) | |

The calibration is chosen on the validation set. Int8 confusion matrix of the kept model (rows: true):

```
             idle    side forward up_down
    idle       98       0       0       0
    side        0      96       0       0
 forward        0      39      55       2
 up_down        0       0       0      97
```

**Known weakness: idle is below one int8 step.** At rest the gyroscope reads about 0.5 dps, the input step is 2 dps
(1 dps with the other calibration): every idle window quantizes to zeros, and the output is exactly 0.25 / 0.25 / 0.25 / 0.25. Idle "wins" only because it is class 0 in a four-way tie. With the finer step, idle
becomes ±1 noise and is taken for `forward`. A fix needs a pre-processing change on both sides (scale or compress
the input, or int16 activations).

To deploy the model trained in the notebook instead, with the files of the TP's Colab code:

```sh
cd host
uv run python scripts/tp5_gesture.py --tflite model_int8.tflite --test-windows test_windows.h
```

## Run

```sh
mise run flash gesture     # or, from firmware/: cargo run --release -p gesture
mise run monitor
```

Open the serial port (any baud rate: it is USB). On each connection the firmware prints:

1. **§3.1** the model information and `Arena used`;
2. **§3.2** one line per test window, to compare with the probabilities printed by `tp5_gesture.py`:
   `Window 1 | expected: side | predicted: side | probs: 0.000 0.996 0.000 0.000 | latency: … us`;
3. the CPU cycles of each operator (the first 16 at most) on test window 1, measured with the DWT (data watchpoint and trace) cycle counter;
4. **§4** one line per window of 200 rows (about 0.47 s): `<class> <prob> | <4 probs> | <latency> us`.

The session ends when the host closes the port (DTR cleared). It starts again when a program opens the port.

A Rev2 board (BMI270 instead of the LSM9DS1) runs parts 1 and 2 only and says so.

## Checked on the PC

- Builds (nanoglia 0.3.0, only the model's operators): about 208 KB flash with CMSIS-NN at `-Os`, before the profiler was added (80 KB of it is the model), about 26 KB static RAM (18 KB of it is the arena).
- The same `.tflite` and test windows run through nanoglia **on the PC (personal computer)** give exactly the TensorFlow Lite
  probabilities: 7 of the 8 operators on CMSIS-NN (`conv2d_s8`, `max_pool2d_s8`, `fully_connected_s8`,
  `softmax_s8`), the reshape in Rust; graph 2.3 KB + context 14.4 KB.

Reference probabilities (`idle side forward up_down`):

```
window 0 | expected: idle     | 0.250 0.250 0.250 0.250
window 1 | expected: side     | 0.000 0.996 0.000 0.000
window 2 | expected: forward  | 0.000 0.902 0.098 0.000
window 3 | expected: up_down  | 0.000 0.000 0.000 0.996
```

## On the board

Measured on 1 December 2026 on a Rev1 board (LSM9DS1), 64 MHz.

- Size: about 211 KB flash (80 KB of it is the model), about 26 KB static RAM (1 KB = 1024 bytes). `Arena used: 16728 B of
  18432 B` (graph 2272 B, context 14448 B), the same as on the PC. The graph and the context add up to 16720 B: the
  arena reports 8 B more.
- Test windows: the board gives the reference probabilities above for the 4 windows, to the last printed digit.
  The output step is 1/256, so the int8 outputs are identical. 7 of the 8 operators run on CMSIS-NN with its DSP
  code paths (the `smlad` instructions are in the image). This is the first run of nanoglia's CMSIS-NN kernels on
  a board in this project.
- Latency per window: **53.4 ms** with CMSIS-NN at `-O2`, **75.5 ms** at `-Os` (41 % slower). The workspace builds CMSIS-NN at
  `-O2` (`[profile.release.package.nanoglia-cmsis-nn-sys]` in `../Cargo.toml`). The rest of the firmware stays at
  `opt-level = "s"`.

Cycles per operator (test window 1, model in flash):

| # | Kernel | Work | `-Os` | `-O2` | `-O3` | `-O3`, model in RAM |
|---|---|---|---:|---:|---:|---:|
| 0 | `cmsis-nn/conv2d_s8` (1 input channel, 3×1 kernel) | 28.5 k MAC | ~1 254 k | 966 k | 976 k | 951 k |
| 1 | `cmsis-nn/max_pool2d_s8` | | 183 k | 150 k | 151 k | 150 k |
| 2 | `cmsis-nn/conv2d_s8` (16 input channels, 3×1 kernel) | 447 k MAC | 2 839 k | 1 955 k | 1 953 k | 1 661 k |
| 3 | `cmsis-nn/max_pool2d_s8` | | 115 k | 98 k | 100 k | 101 k |
| 4 | `rust/reshape` | | 4 k | 4 k | 4 k | 3 k |
| 5 | `cmsis-nn/fully_connected_s8` (2304 → 32) | 73.7 k MAC | 428 k | 241 k | 250 k | 195 k |
| 6 | `cmsis-nn/fully_connected_s8` (32 → 4) | 128 MAC | 3 k | 2 k | 2 k | 2 k |
| 7 | `cmsis-nn/softmax_s8` | | 3 k | 3 k | 3 k | 3 k |
| | **Total** | 550 k MAC | 4 829 k (75.5 ms) | 3 420 k (53.4 ms) | 3 440 k (53.8 ms) | 3 067 k (47.9 ms) |
| | Image of the measured build (`.bin`, 1 KB = 1024 bytes) | | 204.4 KB | 210.9 KB | 214.0 KB | 214.0 KB |

The `-Os` value of operator 0 is the total minus the other operators: its line was lost on the serial port.

- `-O2` gives the full gain. `-O3` adds flash and no speed.
- At `-O3`, reading the weights from RAM instead of flash saves 11 %, mostly in operator 2 and the large fully connected
  layer. The firmware keeps the model in flash.
- The flash instruction cache (`NVMC.ICACHECNF`) is already on: the Arduino bootloader leaves it on. Setting it
  again changes nothing.
- With CMSIS-NN at `-O2`, operator 0 costs about 34 cycles per MAC (about 44 at `-Os`), against about 4.4 for operator 2. With 1 input channel and a 3×1 kernel,
  each output reads only 3 inputs, so CMSIS-NN spends most of the time on im2col and requantization, not on
  multiplications. The first convolution of the touchwood audio encoder also has 1 input channel (9-tap kernel,
  stride 2): measure it before choosing its shape.

Live classification:

- (a) Stable predictions when the board does not move? During a gesture? …
- (b) Accuracy on the board versus on the test set; most confused classes (expected: `forward` taken for `side`): …
- (c) Differences with the training data: different sensor than described (gyroscope, not accelerometer),
  row rate, orientation, amplitude, speed, gyroscope bias of each board: …
