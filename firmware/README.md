# firmware

Rust firmware for the Arduino Nano 33 BLE Sense (nRF52840). No Arduino IDE (integrated development environment) or framework is involved.

| Crate | Kind | What it does |
|---|---|---|
| `board` | lib | Board support: pins, sensor power-up, USB serial, bootloader entry, IMU (inertial measurement unit) detection |
| `acquisition` | bin | Streams the microphone and the IMU (Rev1 only) continuously over USB serial, for dataset collection |
| `inference` | bin | Microphone window → int8 CNN (convolutional neural network) ([nanoglia](https://github.com/AlixANNERAUD/nanoglia)) → zone identifier over USB serial |
| `gesture` | bin | TP 5 (practical work session 5 of the course): IMU gestures (idle, side, forward, up_down) with nanoglia, see [`gesture/README.md`](gesture/README.md) |

**Status:** everything builds. `acquisition` is tested on a Rev1 board: audio streams in real time with no dropped blocks, and taps are visible. `gesture` runs on a Rev1 board and matches the TensorFlow Lite outputs exactly (see [`gesture/README.md`](gesture/README.md#on-the-board)). `inference` is not tested on a board yet.

Size at the latest build (release; flash is text + data, static RAM is data + bss, 1 KB = 1024 bytes):

| Crate | Flash | Static RAM |
|---|---|---|
| `acquisition` | ~26 KB | ~12 KB |
| `inference` | ~117 KB | ~12 KB (8 KB of it is the nanoglia arena) |
| `gesture` | ~211 KB (80 KB of it is the model) | ~26 KB (18 KB of it is the nanoglia arena) |

The application has 960 KB of flash and 256 KB of RAM available. All three crates fit in these limits.

## Setup

With [mise](https://mise.jdx.dev) (`mise.toml` at the repository root), from anywhere in the repository:

```sh
mise trust && mise run setup   # Rust + target, mbx build cache, rust-objcopy, Arduino's bossac, uv,
                               # then gcc-arm-none-eabi + newlib through apt (sudo), then the Python env
mise run doctor                # what is still missing to build and flash
mise run flash gesture         # build, flash, reset (gesture, inference or acquisition)
mise run monitor               # serial console (PORT=/dev/ttyACM1 to choose the port)
```

What it installs, to do it by hand instead:

```sh
rustup target add thumbv7em-none-eabihf      # also pinned in rust-toolchain.toml

# C cross toolchain: nanoglia compiles CMSIS-NN with it (only the headers of newlib are used)
sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi

# Arduino's fork of bossac (the mainline one cannot flash this board), no IDE needed:
curl -LO https://downloads.arduino.cc/tools/bossac-1.9.1-arduino2-linuxaarch64.tar.gz   # or ...-linux64 / -osx
tar xf bossac-*.tar.gz && install -D bin/bossac ~/.local/bin/bossac   # or set BOSSAC=/path/to/bossac

# objcopy: any of rust-objcopy (cargo install cargo-binutils), llvm-objcopy, arm-none-eabi-objcopy
```

On Linux, your user needs access to `/dev/ttyACM*` (the `dialout` group on Debian): `sudo usermod -aG dialout $USER`,
then log in again. `mise run doctor` checks it.

## Build and flash

```sh
cargo build --release                       # all crates
cargo run --release -p acquisition          # build + flash (the only board plugged in)
BOARD=13623e9c cargo run --release -p acquisition   # choose a board by its chip identifier
cargo run --release -p inference
scripts/flash.sh --list                     # list the boards: port, USB identifier, chip identifier
```

`cargo run` calls [`scripts/flash.sh`](scripts/flash.sh), which:

1. converts the ELF (executable and linkable format) file to a raw `.bin`;
2. finds the board. With one board plugged in, it uses that board. With several boards, set `BOARD` to the chip identifier of the board (or a unique part of it, as `/dev/serial/by-id/` shows it) or `PORT` to its port (`/dev/ttyACMx` or a `/dev/serial/by-id/` path). Without `BOARD` or `PORT`, the script stops and lists the boards;
3. opens the port at 1200 baud and closes it: both the Arduino core and our firmware then reboot into the bootloader. The script finds the bootloader port by its USB identifier (`2341:005a`), because its `/dev/ttyACMx` number can change;
4. flashes with `bossac` at `0x10000` and resets.

The script works on Linux only. It stops if another board is already in its bootloader, so that it cannot flash the wrong board. The Arduino core gives a board a different USB serial number than our firmware: use `PORT` for a board that still runs an Arduino sketch.

If the board does not respond (for example after a crash), **double-tap reset** (the light-emitting diode (LED) pulses) and run again.

## Board notes

The Arduino core silently does a few things at boot (`variants/ARDUINO_NANO33BLE/variant.cpp` in ArduinoCore-mbed). `board` does them for us:

| What | Pin | Note |
|---|---|---|
| Sensor rail (VDD_ENV) | P0.22 | **high drive**, otherwise the BMM150 browns out |
| Internal I²C pull-ups | P1.00 | ~10 ms after VDD_ENV |
| Internal I²C (IMU, ...) | SDA P0.14 / SCL P0.15 | 400 kHz |
| PDM microphone (pulse-density modulation) | PWR P0.17, CLK P0.26, DIN P0.25 | 1.28 MHz clock / 80 = 16 kHz |
| RGB LED (active low) | R P0.24, G P0.16, B P0.06 | |
| Bootloader entry | `GPREGRET = 0xB0` + reset | triggered by opening the port at 1200 baud |

- Memory layout ([`board/memory.x`](board/memory.x)): app at `0x10000`. The first 64 KB belong to the Arduino bootloader, **don't overwrite them**.
- IMU: the `LSM9DS1` (Rev1, I²C 0x6B) or the `BMI270` (Rev2, I²C 0x68) is detected from its ID (identifier) register and reported in the info frame. BMI270 support will need its configuration blob of about 8 KB from Bosch.
- There is no debug probe, so logs go over USB serial. With a serial wire debug (SWD) probe on the pads under the board (a Pi Pico running *debugprobe* works), `probe-rs` + `defmt` become possible. That needs a different `memory.x` and runner, and it would erase the bootloader if flashed at 0x0.

## acquisition: wire format

Little-endian frames, decoded by `host/src/touchwood/protocol.py`:

| Offset | Size | Field |
|---|---|---|
| 0 | 2 | magic `A5 5A` |
| 2 | 1 | type: `0` = info (ASCII), `1` = audio, `2` = IMU |
| 3 | 1 | flags: bit 0 = IMU FIFO (first in, first out) overrun before this frame |
| 4 | 4 | sequence number (`u32`): audio block index, or index of the first IMU sample of the frame |
| 8 | 2 | payload length |
| 10 | n | payload |

Payloads:

| Type | Payload |
|---|---|
| info | ASCII `key=value` pairs separated by `; `: firmware version, rates, IMU name and ranges, `fifo_test` |
| audio | `u32` timestamp, then 256 `i16` PCM (pulse-code modulation) samples at 16 kHz |
| IMU | `u32` timestamp, then 1 to 32 samples of 6 `i16`: accelerometer X, Y, Z, then gyroscope X, Y, Z (raw LSB) |

The timestamp is the board time in microseconds at the end of the frame: when the audio block was complete, or when the IMU FIFO level was read (the newest IMU sample is 0 to about 1 ms older). It wraps after about 71 minutes. Audio and IMU share this clock. A linear fit of timestamp against sample index gives the real sample rate and removes the jitter.

IMU (LSM9DS1, Rev1 boards only): accelerometer ±4 g (0.122 mg per LSB), gyroscope ±500 dps (17.5 mdps per LSB), nominal rate 952 Hz. The sensor runs on its own oscillator: the first board runs at 975.6 Hz. The board clock is accurate enough to measure this: against it, the audio (clocked by the 32 MHz crystal) measures 16006 Hz. Use the timestamps, not the nominal rate. The firmware reads the 32-sample FIFO every 10 ms. A Rev2 board (BMI270) streams audio only, and its info frame says `imu_fs=0`.

`fifo_test=a,b,c` in the info frame is a boot self-test: the FIFO level before a read, after the gyroscope registers, and after the accelerometer registers. `20,20,19` (measured on the first board) shows that one sample leaves the FIFO after both register sets are read, as the firmware assumes.

At 16 kHz, 32 KB/s of audio and about 12 KB/s of IMU data go over USB full speed easily. Capture never blocks: if the PC (personal computer) falls behind, frames are dropped and the gap shows up in the sequence numbers.

A session starts when a program opens the port (DTR, data terminal ready, set) and stops when it closes the port (DTR cleared). Each session starts with an info frame. USB enumeration alone does not start a session, because a port prober such as ModemManager opens new `/dev/ttyACM*` ports. When a program closes the port, up to one 64-byte USB packet of the old session stays in the board's USB buffer and reaches the next program before the info frame. The decoder on the PC discards everything before the first valid info frame, and rejects frames whose length does not match their type (the frames have no checksum).

TODO: BMI270 support (Rev2 boards), a synchronisation input pin for time difference of arrival (TDOA), and a check of the audio/IMU alignment with a sharp event (a tap on a board glued under the table).

## inference: nanoglia

- [`inference/models/tap.tflite`](inference/models/tap.tflite) is a **placeholder** (random weights) exported by `host/scripts/export_tflite.py`.
- `host/notebooks/02_training.ipynb` exports the real pipeline as three models into `inference/models/`: `audio_encoder.tflite`, `imu_encoder.tflite` and `head.tflite`. They are not wired into `inference` yet.
- The model is embedded with `include_bytes!` and **loaded at run time** by nanoglia (`Graph::load_in`): the weights are read in place from flash, and the graph and activations live in a static 8 KB `Arena` (no heap). The placeholder needs about 4.6 KB of it; grow the arena for the real models. Re-exporting the model rebuilds the firmware.
- Because loading happens at run time, a model could later come over BLE or serial instead of being built in.
- On connection, the firmware prints `nanoglia: arena <used>/<capacity> B` (use it to shrink the arena), or `model load failed: <reason>` if the model is rejected.
- Flash: about 117 KB with nanoglia 0.3.0 and CMSIS-NN at `-O2` (about 249 KB with 0.2.0, about 34 KB with MicroFlow). The workspace builds CMSIS-NN at `-O2` and everything else at `-Os`. At `-Os` the TP 5 gesture model is 41 % slower (see [`gesture/README.md`](gesture/README.md#on-the-board)). Since 0.3.0 each crate enables only the `op-*` features of its model's operators (in its `Cargo.toml`); every other kernel is left out. A model with another operator fails to load with `UnsupportedOp`: add the operators of a new model there (`host/scripts/export_tflite.py` prints the features).
- The operator-set constraints are listed in §7 of the README at the repository root. The export script checks them.
- Output: one line per window, `zone=<z> conf=<p>% t=<latency>us`.

TODO: tap onset detection on-device (the same energy trigger as `host/src/touchwood/taps.py`), the real front-end normalisation, and the IMU branch and fusion head.
