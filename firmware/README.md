# firmware

Rust firmware for the Arduino Nano 33 BLE Sense (nRF52840). No Arduino IDE (integrated development environment) or framework is involved.

| Crate | Kind | What it does |
|---|---|---|
| `board` | lib | Board support: pins, sensor power-up, USB serial, bootloader entry, IMU (inertial measurement unit) detection |
| `acquisition` | bin | Streams the microphone and the IMU (Rev1 only) continuously over USB serial, for dataset collection |
| `inference` | bin | One board detects a tap, runs the int8 CNN (convolutional neural network) on its microphone and IMU windows with [nanoglia](https://github.com/AlixANNERAUD/nanoglia), and prints the zone over USB serial (Rev1 only), see [inference](#inference-one-board-finds-the-zone-of-a-tap). With a role feature, two boards classify a tap together, see [two boards](#inference-two-boards-find-the-zone-together) |
| `gesture` | bin | TP 5 (practical work session 5 of the course): IMU gestures (idle, side, forward, up_down) with nanoglia, see [`gesture/README.md`](gesture/README.md) |
| `benchmark` | bin | Time and memory of the three int8 parts of the tap CNN (audio encoder, IMU encoder, head) at width 1 and width 2, see [benchmark](#benchmark-time-and-memory-of-the-cnn-parts) |

**Status:** everything builds. `acquisition` is tested on a Rev1 board: audio streams in real time with no dropped blocks, and taps are visible. `gesture` runs on a Rev1 board and matches the TensorFlow Lite outputs exactly (see [`gesture/README.md`](gesture/README.md#on-the-board)). `benchmark` ran on one board on 15 December 2026, and its outputs on the fixed inputs equal the LiteRT reference (see [benchmark](#benchmark-time-and-memory-of-the-cnn-parts)). `inference` builds, and its pipeline is tested on the PC with recorded taps. It is not tested on a board yet.

Size at the latest build (release; flash is text + data, static RAM is data + bss, 1 KB = 1024 bytes):

| Crate | Flash | Static RAM |
|---|---|---|
| `acquisition` | ~27 KB | ~12 KB |
| `inference` | ~168 KB (31 KB of it is the model) | ~104 KB (32 KB of it is the nanoglia arena) |
| `inference`, feature `pair-main` | ~175 KB (33 KB of it is the model) | ~105 KB |
| `inference`, feature `pair-secondary` | ~170 KB | ~104 KB |
| `gesture` | ~211 KB (80 KB of it is the model) | ~26 KB (18 KB of it is the nanoglia arena) |
| `benchmark` | ~190 KB (87 KB of it are the six models) | ~68 KB (64 KB of it is the nanoglia arena) |

The application has 960 KB of flash and 256 KB of RAM available. All the binaries fit in these limits. The sizes are those of `cargo build --release -p <crate>`. A build of the whole workspace (`cargo build --release`) links the nanoglia features of all crates into each binary: `inference` and `benchmark` are then about 15 KB larger. Build each crate alone.

## benchmark: time and memory of the CNN parts

The firmware measures the three int8 parts of the PyTorch CNN on the board, at width 1 and at width 2:

- `audio_encoder`: one microphone window of 800 samples gives 32 values. It runs once for each board;
- `imu_encoder`: one IMU window of 100 rows of 6 values gives 16 values. It runs once for each board;
- `head`: the fused features (149 values for 3 boards) give the 8 zone scores.

The six models are in `benchmark/models/width-1` and `benchmark/models/width-2`. They come from one fit: the configuration `ABC-both-time-4x2-cnn` (boards A, B and C, microphone and IMU, time differences, 4 x 2 zones), seed 0, fold 0, at width 1 and at width 2. The float fits are on the cluster in `~/touchwood-int8/results/fits-width-{1,2}/ABC-both-time-4x2-cnn/seed0-fold0`. `host/scripts/export_torch_cnn.py` exported them to int8 with the LiteRT builtin kernels (see `host/README.md`). The size and the time of a part depend on the architecture, not on the values of the weights. The head of a fit with 4 boards (ABCD) has 199 inputs and is 10048 B, 1600 B more than here. The head is small against the encoders, so this changes the time very little.

Size of the image (`cargo build --release -p benchmark`): 194572 B (190.0 KB) of flash, 69764 B (68.1 KB) of static RAM. The six models are 89152 B. A build of the whole workspace links more nanoglia operators (the features of all crates add up) and gives about 205 KB, so build this crate alone, as `mise run benchmark` does.

### Check the Arm kernels before the lab

From the repository root, run the first command for nanoglia 0.3.0. The second tests the [direct nine-tap convolution](https://github.com/AlixANNERAUD/nanoglia/pull/123) at `26d7017`. That pull request is closed without a merge; the branch `speed-up-nine-tap-depthwise` and the commit stay available. Both use the firmware toolchain, `arm-none-eabi-objdump` and the locked Python environment in `emulation/tools`. The runner reads session `20261208_table1_s2` from `host/data/raw` here or in the main checkout. This session is not in the repository: copy it from the cluster backup before the first run. Use `--data` to select another raw data directory.

```sh
mise run emulate
mise run emulate --direct
```

Unicorn runs the Cortex-M4F image with 1 MiB of flash and 256 KiB of RAM. It checks all 30 checksums, the stored self-test and eight labelled windows from board B against the PC references. For 16 more random inputs per part, it compares every output byte, including the first audio layer at both widths. The run fails on a mismatch or if no packed DSP instruction runs in CMSIS-NN.

The first pass reports arena bytes and peak stack use. The second counts instructions for one `compute` call per part on input 0 and for each operator in a separate run. Stack use is the deepest word written in each pass without interrupts. **Instructions are not cycles.** The emulator cannot check flash wait states, cache effects, all alignment faults, sensors, USB or interrupt load.

### Lab procedure

Everything that needs the PC is done and committed: the models, and `benchmark/models/expected.json`, which holds the output checksums that LiteRT gives on the fixed inputs. In the lab, the first command works with one board plugged in: it builds, flashes, measures and writes the report. With several boards plugged in, the second command chooses one board by its chip identifier:

```sh
mise run benchmark
BOARD=13623e9c mise run benchmark
```

For the comparison, flash the direct convolution after the standard benchmark. This task uses a temporary copy of the firmware workspace and writes a separate report in `host/results/board-benchmark/direct`. It accepts the same `BOARD` setting. The direct build uses 768 B more flash and the same static RAM. The default firmware dependencies stay unchanged. The first run needs network access: it downloads Python 3.12 if it is missing and the nanoglia commit `26d7017`.

```sh
mise run benchmark-direct
```

Use `BOARD` and not `PORT`. After the flash, the board reboots and gets a new port number, and `BOARD` finds the board again by its chip identifier. The list of the chip identifiers is the output of `(cd firmware && scripts/flash.sh --list)`. The script `scripts/flash.sh` works from the directory `firmware/` only. `PORT` is possible: the script waits until the port exists (within `--wait`, 20 s) before it opens it.

The task runs two commands. You can run them by hand: the first builds and flashes, as for the other crates, and the second reads the board, checks the checksums and writes the report:

```sh
(cd firmware && cargo run --release -p benchmark)
(cd host && uv run python scripts/board_benchmark.py run)
```

`board_benchmark.py run` finds the board by its USB product name (`touchwood benchmark`) and waits up to 20 s for it to enumerate after the flash. It opens the port, which starts one measurement pass on the board, and stops at the `end` line. A pass runs 106 inferences of each of the 6 parts in each of the 2 cache states (5 for the checksums, 100 timed, 1 for the operators). The script waits up to 300 s for the `end` line (`--timeout`). It prints the report and writes three files to `host/results/board-benchmark/`, named `<date>-<time>-<chip identifier>`: `.md` (the report), `.csv` (one row for each part and cache state) and `.log` (the lines of the board, as received). The script writes the `.log` file line by line while the bytes arrive, so an interruption (Ctrl+C) or a read error keeps the lines that arrived. While the pass runs, the `.log` file has the name `<date>-<time>.log` and the script renames it at the end. The exit code is 1 if one checksum is wrong, one part is missing or the `end` line is missing. Options: `--board` (recommended) and `--port` (the environment variables `BOARD` and `PORT` are the defaults), `--boards N` (boards in the estimate of one tap, default 3), `--echo` (print the lines of the board while they arrive) and `--input FILE` (parse a saved `.log` instead of reading the port).

The firmware repeats the pass each time a program opens the port. `mise run monitor` shows the raw lines. To measure again without flashing, run `board_benchmark.py run` again.

### What the board prints

One line for each item, as `key=value` pairs separated by spaces:

| Line | Content |
|---|---|
| `benchmark` | Firmware version, chip identifier of the board, CPU clock (64 MHz), timed runs for each part, size of the nanoglia memory, `cache_at_start` (state of the flash instruction cache when the program starts: 0 off, 1 on) |
| `part` | For each part and cache state (`cache=off`, then `cache=on`, in every line below): `.tflite` bytes, input and output bytes, graph bytes, context bytes, `arena_used` and `arena_capacity` (graph and context are in the arena), operator count |
| `time` | Cycles (minimum, mean, maximum, and of the very first inference) and microseconds (minimum, mean, maximum) of one inference |
| `output` | FNV-1a checksum (32 bits) of the int8 output for each of the 5 inputs, `stable=1` if all timed runs gave the first output, and the first output bytes in hexadecimal |
| `operator` | CPU cycles of each operator in one extra run |
| `end` | The pass is complete |

### Method

- One `compute` call is one inference. The DWT cycle counter times it. The copy of the input, the checksum and the serial output are outside the timed region.
- Each part has 5 fixed inputs: noise around the zero point of the input tensor, with amplitudes 8, 16, 32, 64 and 128 (int8 steps). One noise amplitude leaves most encoder outputs at the minimum and would give a weak check. The generator is a xorshift32 (see `fill_input` in `benchmark/src/parts.rs` and in `board_benchmark.py`). Both give the same bytes. `tests/test_board_benchmark.py` holds values of the Python generator that were checked against the Rust functions `fill_input` and `fnv1a`, compiled for the PC: they agreed on all 30 inputs (6 parts, 5 inputs). The test itself does not compile Rust code. It compares the Python generator with these stored values, so it does not detect a change of the Rust function alone.
- The firmware measures each part twice, first with the flash instruction cache off, then on. It sets the cache with `NVMC.ICACHECNF.CACHEEN`. The register is 0 after a reset, and no library code in this firmware sets it. `gesture/README.md` states that the Arduino bootloader leaves the cache on. The benchmark does not rely on this: it sets the state for each measurement and prints the state at the start (`cache_at_start`). The comparison also shows what the earlier `gesture` figure of 53.4 ms (cache state not recorded) would be in each state.
- For each cache state, the checksum pass runs each input once. Then the first input runs 100 times: these runs give the minimum, mean and maximum. The cycles of the very first inference after the change of cache state are `cycles_first`. They are not part of the statistics, and the firmware does not prove that this inference starts with an empty cache.
- The interrupts (USB, timer) stay on. An interrupt inside the timed region adds its cycles to that run, so the maximum can be higher than the minimum. Use the minimum for the cost of the kernels and the mean for the cost in service.
- The model stays in flash, as in `gesture` and `inference`. The six parts share one 64 KB arena, loaded one at a time. The largest part (the audio encoder at width 2) needs 30591 B on the PC.
- The checksum compares the board with the LiteRT builtin kernels. On the PC, nanoglia is bit-exact with them on all six parts and all 5 inputs (`prepare` records both outputs and `tests/test_board_benchmark.py` checks that they are equal). A board that runs CMSIS-NN with its DSP code paths should give the same bytes (the `gesture` board output was identical to the PC). The report shows `ok` when they are equal, `nanoglia-pc` when only the nanoglia output on the PC is equal, `MISMATCH` otherwise, and `unstable` when two runs of one input differ.

The report also gives the time of one tap on one board for each width: 3 audio encoder runs, 3 IMU encoder runs and 1 head run, one after the other. This is an upper bound for a design with one board that runs the whole network. It is not a measurement of a pipeline.

### Prepare again on the PC

You need this only after a change of the models or of the input generator.

Notes on the commands below:

- `cargo build --release --manifest-path nanoglia-check/Cargo.toml`: for the nanoglia reference on the PC (optional)

```sh
cd host
cargo build --release --manifest-path nanoglia-check/Cargo.toml
PYTHONPATH=src uv run --project firmware-export --group export python scripts/board_benchmark.py prepare
PYTHONPATH=src uv run --project firmware-export --group test --with pyserial pytest tests/test_board_benchmark.py
```

To use other models, export a fit with `scripts/export_torch_cnn.py`, copy the three `.tflite` files to `firmware/benchmark/models/width-N` and run `prepare`. The part names must stay `audio_encoder`, `imu_encoder` and `head`. The input sizes can change: the firmware reads them from the model (at most 1024 bytes).

### Limits

- The reports of 15 December 2026 come from one board, `0bacce901d24d6ec` ([standard kernels](../host/results/board-benchmark/20261215-171755-0bacce901d24d6ec.md), [direct convolution](../host/results/board-benchmark/direct/20261215-172537-0bacce901d24d6ec.md)). The PC checks cover the models, the checksums, the stored values of the input generator and the script (parsing, report, log writing, a serial port simulated with a pseudo-terminal and with a fake port object).
- If the host closes the port during a pass (DTR drops), the firmware stops the pass at its next check of DTR, before an inference, and waits for the next connection.
- If a part does not load, the firmware prints `error width=... message=...` for that part and goes on. The most likely cause is an operator that is not enabled (see the `op-*` features in `benchmark/Cargo.toml`) or an arena that is too small.
- The time is for the CMSIS-NN kernels at `-O2` with the model in flash. The first convolution of the audio encoder has 1 input channel: `gesture/README.md` shows that such a convolution costs about 34 cycles for each multiply-accumulate on this board, against about 4.4 with 16 input channels.

## Setup

With [mise](https://mise.jdx.dev) (`mise.toml` at the repository root), from anywhere in the repository:

Notes on the commands below:

- `mise trust && mise run setup`: Rust + target, mbx build cache, rust-objcopy, Arduino's bossac, uv, then gcc-arm-none-eabi + newlib through apt (sudo), then the Python env
- `mise run doctor`: what is still missing to build and flash
- `mise run flash gesture`: build, flash, reset (gesture, inference, acquisition or benchmark)
- `mise run monitor`: serial console (PORT=/dev/ttyACM1 to choose the port)

```sh
mise trust && mise run setup
mise run doctor
mise run flash gesture
mise run monitor
```

What it installs, to do it by hand instead:

Notes on the commands below:

- `rustup target add thumbv7em-none-eabihf`: also pinned in rust-toolchain.toml
- C cross toolchain: nanoglia compiles CMSIS-NN with it (only the headers of newlib are used).
- Arduino's fork of bossac (the mainline one cannot flash this board), no IDE needed.
- `curl -LO https://downloads.arduino.cc/tools/bossac-1.9.1-arduino2-linuxaarch64.tar.gz`: or ...-linux64 / -osx
- `tar xf bossac-*.tar.gz && install -D bin/bossac ~/.local/bin/bossac`: or set BOSSAC=/path/to/bossac
- objcopy: any of rust-objcopy (cargo install cargo-binutils), llvm-objcopy, arm-none-eabi-objcopy.

```sh
rustup target add thumbv7em-none-eabihf

sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi

curl -LO https://downloads.arduino.cc/tools/bossac-1.9.1-arduino2-linuxaarch64.tar.gz
tar xf bossac-*.tar.gz && install -D bin/bossac ~/.local/bin/bossac
```

On Linux, your user needs access to `/dev/ttyACM*` (the `dialout` group on Debian): `sudo usermod -aG dialout $USER`,
then log in again. `mise run doctor` checks it.

## Build and flash

Notes on the commands below:

- `cargo build --release`: all crates
- `cargo run --release -p acquisition`: build + flash (the only board plugged in)
- `BOARD=13623e9c cargo run --release -p acquisition`: choose a board by its chip identifier
- `scripts/flash.sh --list`: list the boards: port, USB identifier, chip identifier

```sh
cargo build --release
cargo run --release -p acquisition
BOARD=13623e9c cargo run --release -p acquisition
cargo run --release -p inference
scripts/flash.sh --list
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
| 2 | 1 | type: `0` = info (ASCII), `1` = audio, `2` = IMU, `3` = sync |
| 3 | 1 | flags: bit 0 = IMU FIFO (first in, first out) overrun before this frame |
| 4 | 4 | sequence number (`u32`): audio block index (also for a sync frame), or index of the first IMU sample of the frame |
| 8 | 2 | payload length |
| 10 | n | payload |

Payloads:

| Type | Payload |
|---|---|
| info | ASCII `key=value` pairs separated by `; `: firmware version, rates, IMU name and ranges, `fifo_test` |
| audio | `u32` timestamp, then 256 `i16` PCM (pulse-code modulation) samples at 16 kHz |
| IMU | `u32` timestamp, then 1 to 32 samples of 6 `i16`: accelerometer X, Y, Z, then gyroscope X, Y, Z (raw LSB) |
| sync | 14 bytes: `u32` hardware block index, `u32` timer ticks at the end of that block, `u16` USB frame number, `u32` timer ticks at that USB frame |

The timestamp is the board time in microseconds at the end of the frame: when the audio block was complete, or when the IMU FIFO level was read (the newest IMU sample is 0 to about 1 ms older). It wraps after about 71 minutes. Audio and IMU share this clock. A linear fit of timestamp against sample index gives the real sample rate and removes the jitter.

IMU (LSM9DS1, Rev1 boards only): accelerometer ±4 g (0.122 mg per LSB), gyroscope ±500 dps (17.5 mdps per LSB), nominal rate 952 Hz. The sensor runs on its own oscillator: the first board runs at 975.6 Hz. The board clock is accurate enough to measure this: against it, the audio (clocked by the 32 MHz crystal) measures 16006 Hz. Use the timestamps, not the nominal rate. The firmware reads the 32-sample FIFO every 10 ms. A Rev2 board (BMI270) streams audio only, and its info frame says `imu_fs=0`.

`fifo_test=a,b,c` in the info frame is a boot self-test: the FIFO level before a read, after the gyroscope registers, and after the accelerometer registers. `20,20,19` (measured on the first board) shows that one sample leaves the FIFO after both register sets are read, as the firmware assumes.

At 16 kHz, 32 KB/s of audio and about 12 KB/s of IMU data go over USB full speed easily. Capture never blocks: if the PC (personal computer) falls behind, frames are dropped and the gap shows up in the sequence numbers.

A session starts when a program opens the port (DTR, data terminal ready, set) and stops when it closes the port (DTR cleared). Each session starts with an info frame. USB enumeration alone does not start a session, because a port prober such as ModemManager opens new `/dev/ttyACM*` ports. When a program closes the port, up to one 64-byte USB packet of the old session stays in the board's USB buffer and reaches the next program before the info frame. The decoder on the PC discards everything before the first valid info frame, and rejects frames whose length does not match their type (the frames have no checksum).

### Synchronisation of several boards

Boards on the same USB bus receive the same start-of-frame (SOF) packet every millisecond, with the same 11-bit frame number. The firmware uses it as a shared clock. It needs no extra hardware. `board/src/sync.rs` implements it, for `acquisition` and for the two-board roles of `inference`:

- `TIMER3` counts at 16 MHz from boot (32 bits, wraps after 268 s).
- PPI (programmable peripheral interconnect) channel 1 copies the timer value into `CC[0]` at each `USBD.EVENTS_SOF`. PPI channel 0 copies it into `CC[1]` at each `PDM.EVENTS_END`, the end of each 256-sample buffer of the microphone. Hardware does both captures, with no interrupt latency.
- The firmware sends one sync frame per audio block, right after the audio frame. The header of the frame holds the block sequence number. The payload holds the hardware block index (see `TIMER4` below), `CC[1]`, the `FRAMECNTR` register of the USB peripheral, and `CC[0]`. A sync frame costs 24 bytes per 16 ms (1.5 KB/s): this is 5 % of the audio rate, so there is no need to send fewer.
- `FRAMECNTR` and `CC[0]` are two reads. The firmware reads `FRAMECNTR` before and after `CC[0]` and retries if a SOF packet arrived in between. It also waits until the packet is between 10 us and 0.99 ms old, because the data sheet does not say when `FRAMECNTR` changes compared with `EVENTS_SOF`. The 10 us value is an assumption that nobody measured on a board. After six attempts without a usable packet (no SOF packet, for example when the bus is suspended), the firmware sends no sync frame for the block.
- `TIMER4` counts the `PDM.EVENTS_END` events. This count is the hardware block index. If the audio callback runs after the end of the next buffer (more than 16 ms late), `embassy-nrf` calls it once for two buffer ends, and the PDM overwrites the previous buffer. One block of audio is lost, and the sequence numbers stay contiguous, so they do not show the loss. The capture register holds the time of the newer buffer, so the firmware sends no sync frame for the block that the callback delivers. The later blocks have a hardware block index that is ahead of their sequence number, by the number of lost blocks. The host uses the index to place each block in time (`sync.py`, field `hidden_lost`).
- The firmware does not use the SOF interrupt. The USB driver of `embassy-nrf` does not clear `EVENTS_SOF`, so the interrupt would fire in a loop.

The host program fits lines through the two sets of times (`host/src/touchwood/sync.py`). The microphone and the timer use the same 32 MHz crystal, so each board has one clock for the audio and the timer. The boards differ from each other by tens of parts per million, and the fit measures this.

Limits:

- The boards must be on the same USB bus, the bus that `lsusb -t` shows under one root hub. Two buses have two frame counters and two SOF phases. The synchronisation is wrong then, and `scripts/sync_check.py` shows it. On a host with an EHCI controller, full-speed devices on its root ports go to a companion controller. Each companion controller has its own frame counter, so two boards on ports of two different companion controllers are not synchronised.
- A hub can add a delay and a jitter to the SOF packets. A USB 2.0 hub regenerates the packets for its full-speed devices from its own frame timer. This project did not measure the delay or the jitter of any hub. Boards on one hub should share the same delay, so a time difference between them should not be affected. This is not measured. A hub with one transaction translator per port can have one delay per port. A board on a hub and a board on a port of the computer have different delays. Plug all the boards into the same hub, or all into ports of the computer, and check with `scripts/sync_check.py`.
- The precision comes from the jitter of the SOF packets of the host controller (not measured yet) divided by the square root of the number of sync frames (62.5 per second), and from the timer step of 62.5 ns. The fit residuals in `sync_check.py` show it. The delay between the SOF packet and its capture should be the same on every board, but it can change by about one bit time (83 ns) from one board to another. The data sheet does not give it.
- `PDM.EVENTS_END` fires after the last sample of a buffer is written to memory. This delay is constant and the same on every board, so it cancels in a time difference.

TODO: BMI270 support (Rev2 boards), and a check of the audio/IMU alignment with a sharp event (a tap on a board glued under the table).

## inference: one board finds the zone of a tap

One Rev1 board under the table detects a tap, classifies it into one zone of the 4 x 2 grid, and prints the zone over USB serial. The board uses no other board and no PC: with a USB power supply only, the RGB LED shows the zone.

The model is the single-board `cnn` of the sweep (board B, microphone and IMU, no time differences, width 1), trained on the knuckle taps of session 2 by `host/scripts/train_single_board.py`. See "Single-board firmware" in [`host/RESULTS.md`](../host/RESULTS.md) for the accuracy and the comparison with the host.

### Pipeline

All the signal processing is in [`inference/src/pipeline/`](inference/src/pipeline/). These files use no hardware. `host/inference-check` compiles the same files on the PC, to replay recorded takes (`host/scripts/inference_parity.py`).

1. **Capture.** The microphone (PDM, 16 kHz, two DMA buffers of 256 samples) and the IMU FIFO (read every 10 ms) run continuously, with the settings of `acquisition`. The capture task runs in an interrupt executor (software interrupt `EGU1_SWI1`, priority 6). It preempts the inference, which runs in thread mode. Two channels hold the blocks (0.5 s of microphone, about 0.6 s of IMU) until the pipeline reads them. Thus the microphone and the IMU continue during an inference, and the second tap of a double tap is not lost.
2. **Detection** (`detect.rs`). A 300 Hz high-pass filter, then the energy of frames of 2 ms. A tap starts at the first frame that is 40 dB above the noise floor. No other tap starts in the next 0.25 s (refractory period). The noise floor is a running estimate of the median frame level. The host uses the median of the whole take, which a device does not have. The 40 dB gate applies before the refractory period, so a low-frequency event does not start the refractory period. There is no detection in the first second.
3. **Onset** (`detect.rs`). The sample-level picker of the host (`touchwood.taps.pick_onset`) on the high-pass signal, 15 ms on each side of the detection frame.
4. **Windows** (`capture.rs`). The microphone window is 800 samples from 80 samples before the onset. The IMU window is 100 samples from 4 samples before the IMU sample at the onset time. The board timestamps of the microphone blocks and of the IMU reads give this sample: the mean offset of the latest 16 blocks and 32 reads, the nominal microphone rate, and the IMU rate measured since the start.
5. **Inputs** (`inputs.rs`, `ADAPTATION` in `main.rs`). The microphone window minus its mean, divided by its peak. The log-energy `log10(peak + 1) / 4.5`. The IMU window in raw LSB. The IMU axes and the log-energy are standardised with running statistics (count, mean and sum of squared deviations for each of the 7 channels). The statistics start from those of the training taps, with the weight of 16 taps (`PRIOR_TAPS`). Each tap is classified with the statistics of the taps before it. The first 64 classified taps after a reset then update the statistics. Later taps do not: the statistics stay until the next reset, which restores the training statistics. The firmware has no rejection, so a false detection or many taps in one zone would move statistics that never stop. The live demonstration on the laptop measured 87.1 % with fixed statistics against 63.8 % with running statistics on a replay in row-major order. The constant `ADAPTATION` in `inference/src/main.rs` selects the behaviour at build time: `Never`, `FirstTaps(64)` (default) or `Always`.
6. **Model** (`model.rs`). Three int8 parts: `audio_encoder` (32 outputs), `imu_encoder` (16 outputs) and `head` (49 inputs: microphone embedding, log-energy, IMU embedding; 8 probabilities).
7. **Decision** (`decision.rs`). A tap less than 0.6 s after the previous tap is the second tap of a double tap. Its zone comes from the mean of the probabilities of the two taps. A third tap starts a new decision.

### Output

One line per event over USB serial, when a program has the port open. The values in this example are not measured:

```text
tap zone=5 col=1 row=1 p=93% level=52dB t=12.34s infer=143ms
double zone=5 col=1 row=1 p=96% level=50dB t=12.71s infer=142ms
dropped ImuTooLate
status selftest=ok cache=on adapt=on floor=-12.3dB imu=955.5Hz taps=12 lost_audio=0 lost_imu=0 arena=21504/32768
```

- `tap`: a single tap, or the first tap of a double tap. `double`: the second tap, with the fused zone and probability.
- `zone` is `row * 4 + col`. Column 0 (tap points `p00` to `p03`) is at the end of boards A and C. Row 0 (tap points `_00` to `_03`) is on the side of boards C and D.
- `level` is the high-pass level above the noise floor. `t` is the onset time since the start. `infer` is the time of the three model parts and of the input computation.
- `dropped`: a detected tap that the firmware cannot classify. `ImuTooLate`, `ImuTooOld` and `NoImuClock`: the IMU window is not complete. `AudioGap` and `ImuGap`: a stream lost samples while the tap was pending.
- `status` comes every 5 s:
  - `selftest`: at the start, the firmware classifies one stored training tap. `ok` means that the int8 output of the head equals the output of the LiteRT builtin kernels on the PC. This checks the three parts, the Arm kernels and the input computation on the board;
  - `cache`: state of the flash instruction cache (`NVMC.ICACHECNF.CACHEEN`), which the firmware turns on at the start;
  - `adapt`: `on` while the taps update the statistics, `frozen` after (see "Inputs");
  - `floor`: noise floor of the detector. `imu`: measured IMU rate. `taps`: classified taps;
  - `lost_audio`: microphone blocks that the channel refused, and PDM buffers that the capture task read too late (from the timestamps). `lost_imu`: IMU blocks that the channel refused;
  - `arena`: used and reserved bytes of the nanoglia memory.
- `model load failed: REASON` or `IMU ... not supported` comes with the status line when the firmware cannot classify.

RGB LED: the colour is the column (red, green, blue, white for columns 0 to 3). The LED is steady for row 0 and blinks for row 1. Green for 1 s at the start means that the self-test passed and the IMU is ready. Steady red means a fault: the status line gives the cause. After a failed self-test the firmware still classifies taps, so the first tap replaces the red with a zone colour; the status line keeps `selftest=fail`.

### Memory

- The three `.tflite` files in [`inference/models/`](inference/models/) are embedded with `include_bytes!` (32136 B) and loaded at run time by nanoglia: the weights stay in flash. The stored tap of the self-test adds 2808 B of flash.
- The graphs and their execution contexts need 21357 B on the PC (portable C kernels): 16511 B for the microphone encoder, 3695 B for the IMU encoder and 1151 B for the head. The firmware reserves 32 KB, because the Arm kernels of CMSIS-NN can need other scratch buffers. The `status` line gives the use on the board: decrease `ARENA_BYTES` from it.
- Other static RAM: 27.7 KB for the capture (microphone, high-pass and IMU rings, and the windows of one tap), 16.3 KB and 10.0 KB for the two channels, 5.8 KB for the float inputs, 2.8 KB for the windows of the self-test.
- Size of the image (`cargo build --release -p inference`): 172312 B (168.3 KB) of flash, 106096 B (103.6 KB) of static RAM.

### Lab procedure

The blocks of this section have no shell comments: zsh without `interactivecomments` reads a `#` as an argument. Replace the upper-case words `CHIP_B`, `SESSION3` and `STAMP` with the real values.

The built-in model was trained on session 2 for the board at position B, (140, 60) cm under the table. In session 2 this board had the chip identifier `13623e9c24daa05e`. After a remount, the board at position B can be another board: `CHIP_B` is the chip identifier of the board that is at position B now (`scripts/flash.sh --list`, and `session.json` of the session).

**Order of the lab session.** The model does not transfer to a new session without new taps (see "Single-board firmware" in [`host/RESULTS.md`](../host/RESULTS.md)), so the demonstration uses a model that also trains on session 3:

1. Measure the model parts on one board with `mise run benchmark` (see [benchmark](#benchmark-time-and-memory-of-the-cnn-parts)). Its width-1 audio encoder and IMU encoder have the shapes of the parts of this firmware, so the benchmark gives the inference time and checks the Arm kernels before anything else.
2. Record session 3 with the four boards on `acquisition`, as `host/DATASET.md` §4.3 describes. Do not record other takes into the session folder: a take with one board would break the loading of the session, and a session folder is append-only.
3. Train and export the model with the taps of board B of session 3 (below).
4. Flash `inference` to the board at position B, and test.

**Train with session 3.** From `host/`:

```sh
lab="$HOME/.cache/touchwood-scratch/single-board-session-3"
uv run --extra cpu python scripts/train_single_board.py --data data/raw \
    --session SESSION3 --board B --extra-training-sessions 20261208_table1_s2 \
    --folds 5 --workers 6 --output "$lab/fit" \
    --firmware-statistics ../firmware/inference/src/pipeline/trained.rs
PYTHONPATH=src uv run --project firmware-export --group export python scripts/export_torch_cnn.py \
    "$lab/fit/final" "$lab/export/final"
cp "$lab"/export/final/*.tflite ../firmware/inference/models/
PYTHONPATH=src uv run --project firmware-export --group export python scripts/inference_parity.py \
    --fits "$lab/fit" --exports "$lab/export" --only final --data data/raw --work "$lab/parity" \
    --skip-streams --firmware-self-test ../firmware/inference/models
cargo test --release --manifest-path inference-check/Cargo.toml
```

- The taps of session 3 that count are its knuckle takes with a tap-point label. The calibration takes of step 2 and the double-tap takes of step 3 of `host/DATASET.md` §4.3 are such takes and load without a labels file. A continuous pass of step 4 counts only after `label_sequence.py` wrote its labels file. Without that file, the loader drops the pass.
- `train_single_board.py` prints the accuracy of a cross-validation on session 3. It takes about 2 minutes. The taps of session 2 join the training taps of each fit. On session 1 this gave 88.5 % outside the band with double taps, against 55.8 % with the 256 taps of session 1 alone.
- The script writes `trained.rs`, the statistics of the new training taps (session 3 and session 2). The three `.tflite` files, `trained.rs` and the two `self_test_*.bin` files must come from the same fit: the commands above write them all. The `inference_parity.py` command checks the firmware code against the host on the windows of the training taps of session 3 (`--only final`, `--skip-streams`) and writes the stored tap of the self-test.
- `cargo test` runs the self-test of the firmware on the PC with the new files. It must pass before the flash.

Optional, before the training: measure the built-in session 2 model on session 3. This needs the labels file of a continuous pass of session 3, and the fits of session 2 (the commands of `host/README.md`, "Single-board firmware"):

```sh
PYTHONPATH=src uv run --project firmware-export --group export python scripts/inference_parity.py \
    --fits "$work/fit" --exports "$work/export" --only final --data data/raw --work "$work/parity" \
    --cross-session SESSION3
```

**Flash and test.** From `firmware/`:

```sh
scripts/flash.sh --list
BOARD=CHIP_B cargo run --release -p inference
PORT=/dev/serial/by-id/usb-touchwood_touchwood_inference_CHIP_B-if00 mise run monitor
```

`flash.sh --list` shows the boards. The second line builds, flashes and resets. The third line opens the serial console: Ctrl+] quits. `CHIP_B` in the port name is the full chip identifier (16 hexadecimal digits). `BOARD` also accepts a unique part of it.

1. Wait for the green LED (1 s), then for a `status` line. Check `selftest=ok`, `cache=on`, `imu=` (about 955 Hz for the board of session 2), `lost_audio=0`, `lost_imu=0` and `arena=USED/32768`.
2. Tap a knuckle in the middle of each zone, with single taps then double taps. Write down `infer=` (inference time) and the zones.
3. The first 64 classified taps update the statistics (`adapt=on`). Spread them over the 8 zones, 8 taps per zone in a mixed order, as the calibration of session 3. Then `adapt=frozen`.
4. A reset of the board restores the training statistics and starts the 64 taps again. To keep the training statistics, or to adapt with every tap, set `ADAPTATION` in `inference/src/main.rs` to `Adaptation::Never` or `Adaptation::Always` and flash again.
5. If the taps give no line, read `floor=` in the `status` line: the tap must be 40 dB above it (`threshold_db` in `pipeline/detect.rs`).

### Limits

- Not tested on a board. The inference time of this firmware is not measured. The benchmark measured the same encoder shapes with the flash cache on: 71.7 ms for the microphone encoder and 8.9 ms for the IMU encoder. The expected time is about 81 ms, plus the computation of the inputs.
- An inference that takes more than about 0.5 s fills the microphone channel. The firmware then loses blocks, counts them in `lost_audio`, and drops the pending tap.
- The count of the PDM buffers that the capture task read too late comes from the timestamps of the blocks, not from a hardware counter as in `acquisition`.
- The detector needs a tap 40 dB above the noise floor. In a loud room the floor rises and weak taps are lost.
- The LSM9DS1 (Rev1) is required. A Rev2 board (BMI270) shows the red LED and classifies nothing.
- The firmware has no rejection: every detected event gets a zone, also an object that is put down on the table.
- The models are built in. A new model needs a new build.

## inference: two boards find the zone together

Two Rev1 boards classify a tap together, with the CNN for the boards A (30, 70) and B (140, 60) and their time difference. All the computation runs on the two boards. The boards have no wire to each other, and they stay on the USB ports of the laptop for power and for the shared clock. A program on the laptop copies the lines of one board to the other board and computes nothing. Not tested on a board.

The same crate builds the three firmwares. A cargo feature gives the role:

| Build | Role | Board |
|---|---|---|
| `cargo build --release -p inference` | single board (the section above) | the board at B |
| `cargo build --release -p inference --features pair-secondary` | secondary: sends one message for each tap | the board at A |
| `cargo build --release -p inference --features pair-main` | main: matches the taps, runs the head, prints the zone | the board at B |

The model is the `cnn` for the boards AB with both sensors and the time difference, at width 1, trained on the knuckle taps of session 2 by `host/scripts/train_single_board.py --boards AB`. The two boards share the encoders. See "Two-board firmware" in [`host/RESULTS.md`](../host/RESULTS.md) for the accuracy and the comparison with the host.

### How it works

1. **Each board** runs the capture, the detection, the onset picker, the windows and the two encoders of the single-board firmware, with its own running statistics.
2. **Shared clock** (`pipeline/shared.rs`, `board/src/sync.rs`). A hardware timer at 16 MHz captures the end of each microphone buffer and the latest USB start-of-frame (SOF) packet, as in `acquisition`. Each board converts the onset of a tap to the frame time: the frame number of the SOF packets, in milliseconds, which all boards on one USB bus share. The host does this conversion with two line fits over a whole take. A board uses the latest 32 sync points (0.5 s) and the ticks per frame measured since its start. The frame number has 11 bits, so the shared time of a tap is a time modulo 2048 ms.
3. **Message** (`pipeline/pair.rs`). For each tap, the secondary board makes a block of 64 bytes: version, board index, counter, shared onset (in 1/65536 ms), standardised log-energy, level, the int8 outputs of its two encoders (32 and 16 values), and a CRC-16. The block does not depend on the transport. Over USB serial, the board prints it as one text line: `pair ` and the block in base64 (93 characters).
4. **Relay** (`host/scripts/pair_relay.py`). The script copies each `pair ` line of the secondary board to the serial port of the main board, byte for byte, and prints the lines of both boards. It does not decode a message.
5. **Match** (`pipeline/pair.rs`). The main board keeps its own taps and the messages for 1 s at most. A message and a tap are the same tap if their shared onsets are 20 ms apart or less (`ALIGN_TOLERANCE_MS` of the host). The time difference is the onset of board B minus the onset of board A, in milliseconds. A tap that only one board heard gets a `single` line and no zone.
6. **Head and decision.** The main board converts the int8 outputs of the two boards to float values, standardises the time difference with running statistics, runs the head (99 inputs) and fuses double taps, as the single-board firmware does.

The adaptation follows `ADAPTATION` in `main.rs`: each board updates its statistics with its first 64 taps after a reset, and the main board updates the statistics of the time difference with the first 64 matched taps.

The message has a board index, and the matcher and the head take the board count from the statistics file (`pipeline/trained_pair.rs`, `BOARDS`). A third board needs a model for three boards and a third role. A radio link can send the 64-byte block as it is, in place of the text line and the relay.

### Output

Lines of the main board. The values in this example are not measured:

```text
tap zone=5 col=1 row=1 p=93% dt=+1.23ms level=52dB t=12.34s infer=143ms
double zone=5 col=1 row=1 p=96% dt=+1.21ms level=50dB t=12.71s infer=142ms
single board=1 level=45dB t=15.02s
single board=0 level=44dB counter=17
bad message Checksum
status selftest=ok cache=on adapt=on floor=-12.3dB imu=955.5Hz taps=12 lost_audio=0 lost_imu=0 arena=21504/32768
role main sync=on frame=16000.12ticks
pairs=11 own_only=1 remote_only=0 bad_messages=0
```

- `tap` and `double`: a tap that both boards heard. `dt` is the time difference, the onset of board B minus the onset of board A. `infer` is the time of the two encoders and of the head on this board.
- `single board=1`: only this board heard the tap. `single board=0`: only the secondary board did. Board 0 is the board at A, board 1 the board at B.
- `bad message`: a `pair ` line that did not decode (`Checksum`, `Length`, `Version` or `Board`).
- `role`: `sync=on` means that the board has the hardware times for the shared clock. It needs the SOF packets of the USB host. `frame` is the measured number of timer ticks in one USB frame (16000 nominal).
- The secondary board prints its `pair ` line and `sent counter=17 level=44dB t=15.01s infer=120ms` for each tap, the same `status` and `role` lines, and `dropped NoSharedClock` for a tap without a shared time.

LED of the main board: as the single-board firmware. LED of the secondary board: white for 0.1 s at each sent tap. Green for 1 s at the start and steady red have the same meaning on both.

Self-test at the start, with `selftest=ok|fail` in the `status` line:

- Secondary board: one stored training tap of board A goes through its two encoders. The int8 outputs must equal those of the LiteRT builtin kernels on the PC.
- Main board: one stored training tap of board B goes through its two encoders. With the stored message of board A for the same tap and their time difference, the int8 output of the head must equal the LiteRT output.

Both roles turn the flash instruction cache on at the start (`cache=on`).

### Memory

| Role | Flash | Static RAM |
|---|---|---|
| `pair-main` | 179376 B (175.2 KB) | 107224 B (104.7 KB) |
| `pair-secondary` | 174392 B (170.3 KB) | 106048 B (103.6 KB) |

- The three `.tflite` files in [`inference/models/pair/`](inference/models/pair/) are 33736 B. The two roles load the three parts. The secondary board does not run the head (6848 B): one code path loads the parts for all the roles.
- The graphs and their contexts need 21405 B on the PC. The arena is 32 KB, as for the single-board firmware.
- The stored taps of the self-tests are 2864 B (secondary) and 2880 B (main).

### Lab procedure

The blocks of this section have no shell comments. Replace the upper-case words `CHIP_A`, `CHIP_B` and `SESSION3` with the real values. `CHIP_A` and `CHIP_B` are the chip identifiers of the boards that are at the positions A and B now (`scripts/flash.sh --list`, and `session.json` of the session). In session 2 the board at B was `13623e9c24daa05e`. After a remount the boards can differ.

The built-in model was trained on session 2. As for one board, the demonstration needs a model that also trains on the taps of the new session. Record session 3 first (`host/DATASET.md` §4.3), with the four boards on `acquisition`.

**Train with session 3.** From `host/`:

```sh
lab="$HOME/.cache/touchwood-scratch/pair-session-3"
uv run --extra cpu python scripts/train_single_board.py --data data/raw \
    --session SESSION3 --boards AB --extra-training-sessions 20261208_table1_s2 \
    --folds 5 --workers 6 --output "$lab/fit" \
    --firmware-statistics ../firmware/inference/src/pipeline/trained_pair.rs
PYTHONPATH=src uv run --project firmware-export --group export python scripts/export_torch_cnn.py \
    "$lab/fit/final" "$lab/export/final"
cp "$lab"/export/final/*.tflite ../firmware/inference/models/pair/
PYTHONPATH=src uv run --project firmware-export --group export python scripts/pair_parity.py \
    --fits "$lab/fit" --exports "$lab/export" --only final --data data/raw --work "$lab/parity" \
    --skip-streams --firmware-self-test ../firmware/inference/models/pair
cargo test --release --manifest-path inference-check/Cargo.toml
```

- The takes of session 3 that count are the same as for one board: the knuckle point takes of steps 2 and 3 load without a labels file, and a continuous pass of step 4 counts only after `label_sequence.py`.
- `train_single_board.py` prints the accuracy of a cross-validation on session 3 (about 3 minutes for the 6 fits).
- The three `.tflite` files, `trained_pair.rs` and the two `self_test_*.bin` files must come from the same fit. The commands above write them all. `cargo test` runs the self-tests of the two roles on the PC with the new files. It must pass before the flash.
- These commands do not change the single-board model (`models/*.tflite`, `trained.rs`).

**Flash the two boards.** From `firmware/`, with the two boards plugged into the same USB bus (the same root hub in `lsusb -t`, as for a recording):

```sh
scripts/flash.sh --list
BOARD=CHIP_A cargo run --release -p inference --features pair-secondary
BOARD=CHIP_B cargo run --release -p inference --features pair-main
ls /dev/serial/by-id/
```

The two ports must show in `/dev/serial/by-id/`, with the names `usb-touchwood_touchwood_pair_secondary_CHIP_A-if00` and `usb-touchwood_touchwood_pair_main_CHIP_B-if00`.

**Run the relay.** From `host/`:

```sh
uv run python scripts/pair_relay.py --log data/live/pair.log
```

The script finds the two boards by these names. With other boards plugged in that have the same roles, give `--secondary` and `--main` with the two port paths. Ctrl+C stops it.

1. Wait for the green LED of both boards, then for the `status` and `role` lines of both. Check `selftest=ok`, `cache=on` and `sync=on` on both, and `lost_audio=0`.
2. Tap a knuckle in the middle of each zone, single taps then double taps. Each tap must give a `sent` line of the secondary board and a `tap` or `double` line of the main board. Write down `infer=` of both boards and `dt=`.
3. The first 64 taps update the statistics. Spread them over the 8 zones, in a mixed order.
4. Read the `pairs=` line: `own_only`, `remote_only` and `bad_messages` must stay small against `pairs`.
5. A reset of a board restores its training statistics.

If the pair does not work, flash the single-board firmware on the board at B (the section above): it needs no second board and no relay.

### Limits

- Not tested on a board. The benchmark measured the same encoder shapes: 71.7 ms and 8.9 ms with the flash cache on. The time of the complete firmware is not measured.
- The hardware times of the SOF packets were tested on boards only in `acquisition`. `sync.rs` reads the frame number with a margin of 10 us that nobody measured.
- The two boards must be on the same USB bus. Two buses have two frame counters, and the time differences are then wrong without any error message: the taps do not match, or `dt` is wrong.
- The shared time is modulo 2048 ms. The match uses a wait of 1 s, so a message that the relay delivers more than 1 s late is not matched.
- A tap that one board does not detect gets no zone. In the replay of session 2, the two boards both heard 1566 of the 1665 labelled taps.
- The relay must run: without it the main board prints only `single board=1` lines.
- The main board reads its serial input in a task of the thread executor. An inference delays the reading. The USB endpoint then holds the bytes, so a line is late, not lost.
- The roles for the positions A and B are fixed in the build: `pair-secondary` uses the statistics of board A, `pair-main` those of board B.

