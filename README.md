# touchwood

> Turn any table into a touch surface. Two Arduino Nano 33 BLE Sense boards fixed under a table recognise **where** you tapped. Compressed neural networks run on the microcontrollers. The boards talk over BLE (Bluetooth Low Energy).

**Status:** internal working notes, early stage. Nothing here is final.

Course project for *IA embarquée* (Embedded AI), 2026-2027. Team of 2, about one month.

---

## 1. Idea

No triangulation is needed. Every location on a surface has its own vibro-acoustic **fingerprint**. A small convolutional neural network (CNN) learns to recognise it. A **second board** at the other end of the table adds spatial cues, such as the energy ratio between the boards (see [§3.1](#31-two-board-setup)). We frame the problem as **classification over zones**. The dataset labels each tap with its position on a 10 cm grid over the whole table, so we choose the zone size after the recording: 4 × 2 zones of 40 cm for the main model, 8 × 4 and 16 × 8 to measure the resolution ([`host/DATASET.md`](host/DATASET.md) §4). Regression of (x, y) is a stretch goal.

The core of the project is to **fit the model onto the microcontroller**. We apply as many techniques from the course as possible and measure the effect of each one.

### Why a single sensor can work (hypotheses to validate)

**Microphone** (board glued under the surface, so it picks up structure-borne sound):

- **Attenuation**: high frequencies die out faster with distance, so the spectral tilt depends on distance.
- **Dispersion**: flexural waves in a plate are dispersive (high frequencies travel faster), so the waveform smears out with distance.
- **Edge reflections**: the delays of the echoes off the table edges depend on where the tap happened.
- **Modal excitation**: a tap on a node of a mode does not excite that mode, so each position excites a different mix of resonances.
- **Structure versus air arrival**: the same tap arrives through wood (about 3000 m/s) and through air (343 m/s). At 50 cm the two are about 1.3 ms apart (about 21 samples at 16 kHz). This could act as a distance cue. *Unverified.*

**IMU (inertial measurement unit)**:

- When the flexural wave passes under the board, the surface tilts locally. The gyroscope measures this. The ratio of rotation on the X and Y axes may encode the **direction** of arrival.
- ⚠️ This is the weakest hypothesis. The IMU sample rate is at most about 1 kHz, and a heavy table barely moves. A lighter, thinner surface (desk panel, shelf, door) should help a lot.

Working assumption: **the microphone carries most of the information and the IMU is a bonus.** A per-modality ablation will tell.

---

## 2. Hardware

| Device | Role |
|---|---|
| 3× Arduino Nano 33 BLE **Sense** (nRF52840, Cortex-M4F @ 64 MHz, **1 MB flash / 256 KB RAM**) ✅ confirmed | Target: always-on sensing and inference. One board is the *main* board, the other is a *secondary* board. |
| Other Arduino Nano boards (exact model **to be determined**) | If it is a Nano ESP32, it could be used for Wi-Fi CSI (channel state information), see [§11](#11-parked-ideas) |
| Raspberry Pi | Runs the demo (receives zone events); cross-platform benchmark |
| Jetson Nano | Teacher training / inference, TensorRT benchmark |
| *(optional)* piezo disc(s) on an analog pin | Plan B contact microphone; two of them would allow real time-difference-of-arrival (TDOA) |

The dataset design records with the **three** Sense boards at the same time ([`host/DATASET.md`](host/DATASET.md) §1).

Board revision: the `acquisition` firmware detects it from the IMU and prints it when the port opens. The three boards checked on 1 December 2026 are **Rev1** (LSM9DS1), with chip identifiers `969305309bfdddb5`, `13623e9c24daa05e` and `2c793daf48495e48`.

- **Rev1**: LSM9DS1 IMU. The Arduino library defaults to about 119 Hz. It can go to 952 Hz by setting registers.
- **Rev2**: BMI270 + BMM150. The accelerometer goes up to about 1.6 kHz and the gyroscope higher.

---

## 3. Pipeline

Pipeline of one board. Each board runs it. The microphone gives a PDM (pulse-density modulation) signal. GPIO means general-purpose input/output pin.

```mermaid
flowchart TD
    MIC["Mic (PDM, 16 kHz)"] --> TRIG{"energy threshold<br/>always-on, near-zero cost"}
    IMU["IMU (~1 kHz)"] --> WIN
    TRIG -- tap detected --> WIN["capture window<br/>~50 ms audio + ~100 ms IMU, aligned on onset"]
    WIN --> AE["audio encoder<br/>(Conv on raw waveform)"]
    WIN --> IE["IMU encoder<br/>(Conv on 6 axes)"]
    AE & IE --> F["fusion head → zone id<br/>(or embedding sent to the other board)"]
    TRIG -- no tap --> SLEEP["sleep"]
```

The board sleeps between taps. This gives an energy-per-inference argument.

### 3.1 Two-board setup

```mermaid
flowchart LR
    subgraph T["Table (top view)"]
        direction LR
        B["Board B<br/>secondary"] ~~~ Z["tap zones"] ~~~ A["Board A<br/>main"]
    end
    B -- "BLE: raw window / embedding / logits" --> A
    A -- "serial / BLE: zone id" --> PI["Raspberry Pi<br/>(demo)"]
    A <-. "optional GPIO sync wire<br/>(µs alignment, for TDOA)" .-> B
```

Put the boards far apart: the further apart they are, the stronger the cues. Keep each board away from the two centre lines of the table: on a centre line, a board receives the same signal from two mirror-image taps. The deployed layout uses A (30,70), B (140,60), C (50,10) cm on an 80 x 160 cm table. In this section, A is the main board and B the secondary board of the deployed system. In the dataset, A, B and C are the names of the three boards, after their positions (`host/DATASET.md` §2).

For the dataset, **three boards record every tap at the same time** at the documented positions. `host/scripts/board_layout.py` chose these positions with a geometric score ([`host/DATASET.md`](host/DATASET.md) §2). Configurations with 1, 2 or 3 boards are then compared on the same taps, without a new recording.

**What the second board adds, from easiest to hardest:**

1. **Inter-board energy ratio** (recommended). The closer board gets the stronger signal. The broadband and per-band energy ratios tell which side the tap was on and roughly how far.
   - Only **coarse synchronisation** is needed. We only have to match the same tap on both boards, within a few ms. BLE is enough.
   - The cue **transfers across tables** much better than raw fingerprints. This helps the generalisation goal.
2. **Two fingerprints instead of one.** Each board sees the tap from a different viewpoint. The two fingerprints disambiguate each other.
3. **Time difference of arrival (TDOA).** Flexural waves in wood travel at roughly a few hundred m/s and are dispersive. A 10 cm path difference is about 200 µs, or about 3 samples at 16 kHz.
   - TDOA needs clocks aligned to **tens of µs**. The jitter of ArduinoBLE is of the order of one millisecond, so it is unusable for this.
   - With only 2 sensors, TDOA gives a hyperbola, not a point. It is still useful combined with the fingerprints.
   - Options to get the synchronisation:
     - ✅ **A wire between the boards**: a general-purpose input/output (GPIO) synchronisation pulse. Trivial and near-perfect.
     - **nRF52840 radio timestamping** (experimental): wire the RADIO address event to a TIMER capture through the programmable peripheral interconnect (PPI). This allows sub-µs synchronisation over the air. It means leaving the Arduino BLE stack (Zephyr / Embassy / bare radio). It is a good fit for the Rust track.
     - **A cue that needs no synchronisation** (idea, not tested): if the structure-versus-air arrival gap is confirmed (§1), each board measures its *own* distance to the tap. Two distances intersect as two circles. This gives a position without any synchronisation between boards.

**Fusion strategies (distributed inference / split computing):** what does B send to A?

| B sends | Payload | Trade-off |
|---|---|---|
| Raw window (50 ms @ 16 kHz, int16) | ~1.6 KB | Early fusion. Best accuracy potential, highest radio energy and latency. |
| int8 embedding from B's feature extractor | ~32 B | **Split computing**: each board runs the extractor and A runs the fusion head. |
| Per-zone probabilities (int8) | ~9 B | Late fusion. Cheapest, least expressive. |

To measure for each strategy: accuracy, bytes on air, radio energy, end-to-end latency (tap → decision on A), and flash / RAM on each board.

The three-board layout supports 2D spatial cues. USB start-of-frame synchronisation is merged but not yet validated on hardware. Session 1 has no sync data and uses host arrival time, about 0.1 ms.

### 3.2 Model architecture

The architecture was originally shaped by the operator set of MicroFlow (see [§7](#7-firmware-rust)). MicroFlow had no Concat operator, so there is **one model per branch, and the fusion happens in Rust**. This still matches the BLE split-computing design. nanoglia, the engine now used, would also allow fusion inside one model.

```mermaid
flowchart LR
    subgraph AE["audio encoder · shared by both boards · ~6 k params"]
        direction TB
        a0["raw audio (1, 800, 1)<br/>50 ms @ 16 kHz, peak-normalised"] --> a1["Conv 1×9, 16, stride 2 + BN + ReLU"]
        a1 --> a2["Conv 1×5, 32, stride 2 + BN + ReLU"]
        a2 --> a3["DWConv 1×5 + AvgPool ÷2 + Conv 1×1, 32  ×2"]
        a3 --> a4["AvgPool (full width) → 32-d"]
    end
    subgraph IE["IMU encoder · shared · ~2 k params"]
        direction TB
        i0["IMU (1, 100, 6)"] --> i1["Conv 1×5, 16 + BN + ReLU"]
        i1 --> i2["Conv 1×5, 16, stride 2 + BN + ReLU"]
        i2 --> i3["AvgPool (full width) → 16-d"]
    end
    a4 --> CAT
    LE["loge = log10(peak + 1) / 4.5"] --> CAT
    i3 --> CAT
    CAT["concat in Rust, per board:<br/>[audio 32 | loge 1 | imu 16] × 2 boards = 98"] --> H
    subgraph H["fusion head · ~3.5 k params"]
        direction TB
        h1["Dense 32 + ReLU"] --> h2["Dense n_zones + Softmax"]
    end
```

- **Student:** about 12 k parameters (audio encoder 6 k, IMU encoder 2 k, head 3.5 k). We train it on synthetic data and export it to int8. That is about 11 KB of int8 weights for the whole pipeline.
- **Downsampling in the depthwise blocks** is an `AveragePooling2D((1, 2))` after a stride-1 depthwise conv, because TensorFlow cannot train a `DepthwiseConv2D` with unequal strides like `(1, 2)` on CPU.
- **Per-board normalisation:** each board normalises its window by its own peak, so it can run its encoder alone. The peak is kept as a `loge` feature, so the head still sees the energy ratio between boards.
- **Training strategy** (`host/notebooks/02_training.ipynb`): **joint end-to-end training**, plus auxiliary per-branch classifiers and *branch dropout* (randomly zeroing a whole modality or board) against modality competition. This also makes the head robust to a missing board. We freeze the encoders only for few-shot calibration on a new session, for fair comparisons of fusion strategies and for part-by-part compression. On synthetic data, calibrating with 5 taps per zone: frozen encoders reach 99.9 %, versus 96.5 % with everything unfrozen, because the unfrozen model overfits.
- **Teacher** (trained on a PC, a personal computer, or on a Jetson): the same structure, 4-8× wider and deeper, with residual connections. It can take a spectrogram as input and early-fuse the raw data of both boards. We then distill it into the student.
- **Calibration variant:** the same extractors, with an embedding normalised in the L2 norm and nearest-prototype classification instead of the last Dense layer.
- **Ablations:** raw waveform versus log-mel input, one versus two boards, with versus without IMU.
- Since the student is already small, we also optimise for **latency and energy**, not only size. A higher PDM (pulse-density modulation) sample rate and longer windows would also make the model bigger (the nRF52840 PDM goes above 16 kHz; to be checked).

### 3.3 Datasets

**No public dataset matches**, and none can: the fingerprint depends on the table, the board and where it sits. We collect our own data: 128 points × 15 taps per session (10 with a finger, 5 with a knuckle), about 75 min per session. Related public material:

- Low-energy impacts on a thin plastic plate, 4 corner PZT sensors (Univ. of Patras): [paper](https://deepai.org/publication/dataset-impact-events-for-structural-health-monitoring-of-a-plastic-thin-plate), [Zenodo](https://zenodo.org/record/7199346). Useful to prototype the pipeline or pre-train the teacher before our own data exists.
- Surface-vibration gestures on a desk, 9,000 events including taps and knocks: [arXiv 2605.10110](https://arxiv.org/pdf/2605.10110). Check whether the data is released.
- Background noise for augmentation and a "not a tap" class: ESC-50, FSD50K, MUSAN, DEMAND.
- Method references without public data: [Knock&Tap](https://dl.acm.org/doi/fullHtml/10.1145/3461615.3485428), and [SurfaceVibe](https://dl.acm.org/doi/10.1145/3055031.3055077), which models dispersion and reflections on surfaces.

### 3.4 Generalising to a new table (stretch goal)

- **Baseline:** one model per surface, retrained for each surface.
- **Stretch:** train an **embedding extractor** (prototypical network / metric learning) on data from 5-10 different surfaces. On a new table, the user taps each zone 5-10 times and the board stores the mean embedding per zone. Inference is then a nearest-prototype lookup.
- This means **no backpropagation on the microcontroller (MCU)**, and calibration takes about 30 s.

---

## 4. Course techniques we apply

The deliverable is a **cumulative ablation table**: the same model, step by step, measured **on the device**. SVD is singular value decomposition. QAT is quantization-aware training.

| Step | Accuracy | Parameters | Flash | RAM (arena) | On-device latency | Energy / inference |
|---|---|---|---|---|---|---|
| Teacher (float32, PC/Jetson) | | | ❌ does not fit | | | |
| Student, trained from scratch | | | | | | |
| Student + knowledge distillation | | | | | | |
| + structured pruning / low-rank (SVD) | | | | | | |
| + weight clustering | | | | | | |
| + QAT int8 | | | ✅ | | | |

Checklist:

- [ ] Efficient architecture (1D CNN, depthwise-separable convolutions)
- [ ] Knowledge distillation (from a large teacher to a small student; temperature, α sweep)
- [ ] Pruning: unstructured (magnitude) **versus** structured (channels). Show that only structured pruning reduces latency and RAM under TFLite Micro.
- [ ] Low-rank factorisation (singular value decomposition, SVD) of dense / convolution layers
- [ ] Weight sharing / clustering, plus compression (zip / Huffman)
- [ ] Activation sparsity (ReLU threshold, L1-norm penalty on activations)
- [ ] Quantization: post-training quantization (PTQ: dynamic range, float16, full int8) **versus** quantization-aware training (QAT)
- [ ] Deployment: nanoglia (Rust) as the main path; TFLite Micro (C++) as a comparison point (latency, flash, RAM)
- [ ] Metrics: accuracy / confusion matrix, size, peak RAM, latency, energy
- [ ] Pareto plot: accuracy versus size, and accuracy versus latency
- [ ] Classical baseline: Location Template Matching (cross-correlation + k-nearest neighbours, k-NN) versus CNN, comparing both accuracy and cost
- [ ] Cross-platform benchmark of the same model: Arduino versus Raspberry Pi versus Jetson
- [ ] Distributed inference over BLE: early versus split (embedding) versus late fusion (§3.1)
- [ ] Ablations by sensor (1, 2 or 3 of the boards A, B and C) and by modality (microphone / IMU)

---

## 5. Roadmap

### Week 1: feasibility (go / no-go)

- [ ] Identify the board revision (Rev1 / Rev2) of the three Sense boards (the `acquisition` firmware reports it, with the chip identifier). Get the microphone and the IMU streaming over serial at the highest usable rates.
- [ ] Data logger: firmware that streams raw samples, plus a Python script that saves labelled taps from **all boards at once** (all on USB).
  - ✅ Written, *not yet tested on hardware*: `firmware/acquisition` (continuous microphone) + `host/scripts/record.py`. IMU streaming is still TODO.
  - Alignment on the PC is fine for energy ratios and fingerprints, but **not** for TDOA, because of USB jitter.
  - For TDOA, the boards need a common time base before the first session: it cannot be added to recordings afterwards. The `acquisition` firmware records the USB start-of-frame packets with a hardware timer, with no extra hardware ([`host/DATASET.md`](host/DATASET.md) §2). It is not validated on boards yet. A GPIO synchronisation wire is the fallback.
- [ ] Record Phase 0 of [`host/DATASET.md`](host/DATASET.md): the 128 points × 5 taps, finger only, with the three boards. Use guided recording, or the continuous mode with offline labels used in session 1. Record noise takes and use `host/scripts/recover_take.py` after a crash.
- [ ] Plot spectrograms and gyroscope traces per zone. Can we see a difference by eye? (`host/notebooks/01_feasibility.ipynb`)
- [ ] Quick k-NN / random forest on:
  - one board, two boards and more (energy ratios plus the feature sets of each board);
  - **microphone only**, **IMU only** and **both**.
- **Go** if above about 90 % on 4 × 2 zones. **Use several boards** if they clearly beat a single board. **Otherwise**, try a lighter surface or a piezo, or pivot.
- [ ] Minimal BLE link (`trouble-host` + `nrf-sdc`): B notifies A with a small payload on each tap. Measure the latency.
- [ ] nanoglia model running on the board: ✅ the gesture model of TP 5, a practical work session of the course (`firmware/gesture`), runs on a Rev1 board with outputs identical to TensorFlow Lite, 53.4 ms per inference. `firmware/inference` (placeholder model) is not flashed yet.

### Week 2: data and first models

- [ ] Onset detection and windowing (on the PC first, then ported to the firmware).
- [ ] Dataset v1 ([`host/DATASET.md`](host/DATASET.md), Phase 1): 16 × 8 points, three boards, finger and knuckle, ≥ 4 sessions varying one factor at a time (person who taps, day, objects on the table, boards re-glued). **Stream the IMU first.**
- [ ] Teacher model (large, PC/Jetson) and baseline student.
- [ ] Deployment pipeline and on-device measurement harness (latency, arena size, energy).

### Week 3: compression

- [ ] Distillation, then pruning, SVD, clustering and QAT, filling the ablation table.
- [ ] Per-modality ablation (microphone / IMU / both) and per-board ablation (subsets of A, B and C).
- [ ] Fusion strategies over BLE (raw / embedding / logits): accuracy versus bytes versus energy versus latency.
- [ ] *(stretch)* Multi-surface dataset and embedding plus on-device calibration.

### Week 4: integration and report

- [ ] Real-time demo: tap zones control something on the Raspberry Pi (music player, game, slides).
- [ ] Robustness study (moved objects, a different person tapping).
- [ ] Report and presentation.

### Suggested split

- **A:** data, models, distillation and compression (Python).
- **B:** firmware, deployment and on-device measurements (Rust).

Swap and review each other's work regularly.

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| IMU signal too weak for direction | Lighter surface, knuckle taps, piezo plan B, accept a microphone-only model |
| Fingerprint drift (objects on table, board moved) | Varied data, augmentation, few-shot calibration (stretch) |
| Microphone / IMU synchronisation (different rates, I²C latency) | Align both windows on the detected onset; use the IMU FIFO (first in, first out) buffer |
| Synchronisation between boards too poor for TDOA (BLE jitter ~ms) | Rely on energy ratio and fingerprints, which only need coarse synchronisation; for the dataset, a synchronisation from the USB start-of-frame packets (a GPIO wire as fallback); radio timestamping as a stretch goal |
| BLE link adds latency or drops packets | Late fusion fallback (A decides alone if B's message is late); measure the end-to-end latency |
| Model already tiny, so little left to compress | Start from a deliberately large teacher; report the full trade-off curve |
| Rust toolchain eats the schedule | Workspace already builds (acquisition + inference). Fallback: Arduino C++ / TFLite Micro for whatever blocks |
| nanoglia lacks an operator we need | Design the model within its operator set (§7); add the kernel to nanoglia (custom backend); TFLite Micro as fallback |

---

## 7. Firmware (Rust)

Lives in [`firmware/`](firmware/), a Cargo workspace with three crates: `board` (shared board support), `acquisition` (data collection) and `inference` (nanoglia). Full details in [`firmware/README.md`](firmware/README.md).

- **Stack:** Embassy (`embassy-nrf` 0.11, async), `embassy-usb` (CDC-ACM serial), nanoglia (`.tflite` loaded at run time, CMSIS-NN kernels). For BLE later: `trouble-host` + `nrf-sdc`.
- **Flashing without the Arduino IDE (integrated development environment):** `cargo run --release -p <crate>` converts the ELF (executable and linkable format) file to a `.bin`, does a "1200 baud touch" to reboot into the Arduino bootloader, and flashes with Arduino's fork of `bossac` (the mainline one does not work). The app is linked at `0x10000`, after the bootloader.
- **No debug probe** on the board, so logs go over USB serial. A serial wire debug (SWD) probe (a Pi Pico running *debugprobe*) would enable `probe-rs` + `defmt`.
- **What the Arduino core does silently**, now done in `board`: sensor rail P0.22 (high drive), I²C pull-ups P1.00, microphone power P0.17.

**Inference engine: [nanoglia](https://github.com/AlixANNERAUD/nanoglia)** (0.3.0, `cmsis-nn` + `kernels`, int8 only, only the `op-*` features of each model's operators). It loads the `.tflite` at run time from flash, runs it bit-exact with TensorFlow Lite, uses the CMSIS-NN kernels (Cortex-M4 DSP) where they apply, and takes all its memory from a static arena. It replaced MicroFlow, which compiled the model into Rust at build time. MicroFlow had a much smaller operator set and no hardware kernels.

**Model constraints:**

- **59 operators run on int8** with the backends we enable (list in `host/src/touchwood/export.py`, from nanoglia's [supported operators](https://github.com/AlixANNERAUD/nanoglia/blob/v0.3.0/documentation/reference/supported-operators.md)): convolutions (including depthwise and transposed), Dense, average / max pooling, `MEAN`, `SOFTMAX`, `ADD` / `SUB` / `MUL`, `CONCATENATION`, `PAD`, layout ops, activations. Concat, Add (residuals), MaxPool and global average pooling are therefore available.
- Since 0.2.0, `EXPAND_DIMS` / `SQUEEZE` too: Keras `Conv1D` exports as is (Conv2D with a `(1, k)` kernel still works).
- Not on int8 without the `float` feature: `DIV`, `EXP`, `LOG`, `NEG`, `SQRT`.
- Static batch size 1, otherwise `Flatten` emits `SHAPE` / `PACK`.
- Dense layers can use TensorFlow's default **per-channel** quantization (MicroFlow needed per-tensor).
- Memory is known ahead of time: one arena block for the graph and one for the execution context, nothing per inference. The firmware prints the arena use on connection.

The current student was designed for the smaller operator set of MicroFlow (no Concat, no Add, no MaxPool) and still respects it. Those restrictions can now be lifted: in-graph fusion, residual blocks, max pooling for transient peaks.

`host/scripts/export_tflite.py` exports int8 models and checks the operator set.

**Engine work left, by expected value for this project.** Measure first: time each layer on the board (`compute_with` gives a per-operator hook) with the data watchpoint and trace (DWT) cycle counter. `firmware/gesture` does this on each connection.

| Item | Gain | Why it matters here |
|---|---|---|
| Time the real models on the board | **latency** | The CMSIS-NN DSP path gives the TensorFlow Lite outputs exactly on a Rev1 board (TP 5 gesture model, [`firmware/gesture/README.md`](firmware/gesture/README.md#on-the-board); [nanoglia issue #2](https://github.com/AlixANNERAUD/nanoglia/issues/2) tracks the validation on boards). Its speed depends on the layer shape. With CMSIS-NN at `-O2`, a convolution with 16 input channels takes about 4.4 cycles per MAC (multiply-accumulate operation), and a convolution with 1 input channel takes about 34 cycles per MAC. The audio encoder costs about 0.77 M MAC per tap (IMU 0.1 M, head 3.7 k, per the TFLite converter). Its first convolution has 1 input channel: time it with random weights |
| Size the arena for the real models | RAM | 32 KB reserved for the three parts of the single-board CNN, which need 20.9 KB on the PC (portable C kernels). Read the use on the board in the `status` line and decrease the reservation |
| Flash size | flash | ~160 KB for `inference` with the single-board CNN (nanoglia 0.3.0, CMSIS-NN at `-O2`): only the kernels of the operators enabled with `op-*` features are linked; a new operator in the model means a new feature in `firmware/inference/Cargo.toml`. Still far below the 960 KB available |

We found and fixed one bug in MicroFlow (an all-zero Dense bias made the macro panic): [PR #19](https://github.com/matteocarnelos/microflow-rs/pull/19), approved upstream. It no longer affects this project.

---

## 8. Host (Python)

Lives in [`host/`](host/): recording, notebooks, training and export. Details in [`host/README.md`](host/README.md).

Managed with [uv](https://docs.astral.sh/uv/), on **Python 3.13**. Python 3.14+ is not an option yet: TensorFlow, ExecuTorch and the PyTorch→TFLite converter (LiteRT Torch) have no wheels for it, and LiteRT Torch has no Linux aarch64 wheels at all.

```sh
cd host
uv sync --extra cpu         # or --extra cuda (NVIDIA, x86_64) / --extra mps (macOS): pick exactly one
uv run jupyter lab
```

---

## 9. Repository layout

```
mise.toml                tools, system packages and tasks: `mise run setup`, `mise tasks`
firmware/                Rust, runs on the Nano 33 BLE Sense (Cargo workspace)
  board/                 pins, power-up, USB serial, bootloader entry, IMU detection
  acquisition/           streams the microphone over USB for dataset collection
  inference/             one board: tap detection, int8 CNN with nanoglia, zone over USB
    models/*.tflite      exported by host/scripts/export_torch_cnn.py
  gesture/               TP 5: IMU gestures with nanoglia (side test of the stack)
  scripts/flash.sh       cargo runner: objcopy + 1200 baud touch + bossac
host/                    Python, runs on the PC (uv project)
  src/touchwood/         shared code: protocol, taps, dataset, model, export
  scripts/               record.py, export_tflite.py, tp5_gesture.py, tflite_ops.py
  notebooks/             01_feasibility.ipynb, 02_training.ipynb, then distillation / compression
  data/raw/              recordings (git-ignored)
```

---

## 10. References

- Knock&Tap: classification and localisation of knock and tap gestures (array of 4 microphones): <https://pure.seoultech.ac.kr/en/publications/knockamptap-classification-and-localization-of-knock-and-tap-gest/>
- MIT, Passive acoustic sensing for tracking knocks on large displays: <https://aspirin.media.mit.edu/responsive/wp-content/uploads/sites/4/2013/12/Passive-Acoustic-Sensing-for-Tracking-Knocks-Atop-Large-Interactive-Displays.pdf>
- TapLock, tap detection with an accelerometer on a Nano 33 BLE Sense: <https://www.hackster.io/taplock/taplock-a-bike-lock-with-machine-learning-85641c>
- nanoglia, the TFLite runtime used in the firmware: <https://github.com/AlixANNERAUD/nanoglia>
- MicroFlow, the Rust TinyML engine used before nanoglia: <https://arxiv.org/abs/2409.19432>
- Burn, `no_std` mode: <https://burn.dev/books/burn/advanced/no-std.html>
- Zephyr board notes for the Nano 33 BLE (flashing, bossac): <https://developer.nordicsemi.com/nRF_Connect_SDK/doc-legacy/1.6.1/zephyr/boards/arm/arduino_nano_33_ble/doc/index.html>
- Course material: TinyML, quantization, pruning / clustering (TP3), knowledge distillation (TP4)
- WiFinger, fine-grained finger gesture recognition with Wi-Fi: <https://arxiv.org/abs/2106.00857>
- Espressif TFLite Micro port with ESP-NN kernels: <https://github.com/espressif/esp-tflite-micro>

---

## 11. Parked ideas

Not in the plan, kept here for reference.

- **BLE "radar" with the Nano's radio.** Not viable.
  - Range resolution is c / 2B: about 75 m for one 2 MHz BLE channel, about 1.9 m across the whole 80 MHz band.
  - The nRF52840 only reports the RSSI (received signal strength indicator). It supports neither angle of arrival (AoA) nor angle of departure (AoD) direction finding, nor BLE 6.0 Channel Sounding. Those features are on the nRF52833 / nRF5340 and nRF54L series.
  - A multi-channel RSSI fingerprint of the *arm* position might separate left from right. That would be a possible negative-result experiment at most.
- **Wi-Fi CSI (channel state information) with ESP32 boards** (Nano ESP32 / ESP32-S3).
  - CSI gives about 52 subcarriers (amplitude + phase) per packet, which is far richer than the RSSI. It senses the *hand / arm position*, not the tap itself. It therefore complements the vibration sensing: vibrations tell *when* the tap happened, CSI tells *where* the hand is.
  - Place the transmitter (TX) and receiver (RX) on opposite sides of the table so the hand crosses the first Fresnel zone (radius about 18 cm at mid-link for 1 m at 2.4 GHz).
  - Downsides: very sensitive to the environment (people moving, posture), and it doubles the acquisition chain.
  - If we try it, run the same week-1 test on CSI only.
  - An alternative without new hardware is Nexmon CSI on a Raspberry Pi 3B+ / 4.
  - Prior art: **RuView / "WiFi DensePose"**, an open-source project that went viral. It claims to estimate body pose, breathing and heart rate, even through walls, from a router plus several ESP32-S3 boards reading CSI ([coverage](https://www.opensourceforu.com/?p=97115), [PyPI](https://pypi.org/project/wifi-densepose/2.0.0a1/), [a GitHub fork](https://github.com/meterup/ruview)).
    - Its figures are self-reported and unverified (some, like "54K fps", look doubtful), and it is beta software.
    - The underlying science is solid: it builds on CMU's *DensePose from WiFi* (Geng et al.).
    - It confirms that ESP32-S3 + CSI is the right stack, but these systems sense whole-body motion with several boards. A finger tap on a zone of about 20 cm is much finer-grained.
- **Magnetic stylus + magnetometer**: a real localisation technique, but short range (about 10-20 cm) and it changes the concept.
- **Capacitive electrodes** (copper tape under the table): proximity sensing at a few cm range; it needs several electrodes to localise.
