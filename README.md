# touchwood

> Turn any table into a touch surface. Arduino Nano 33 BLE Sense boards fixed under a table recognise **where** you tapped. An int8 neural network runs on the microcontrollers.

Course project for *IA embarquée* (Embedded AI), 2026-2027. Team of 2.

**Results so far** (one table of 160 x 80 cm, 8 zones of 40 x 40 cm, knuckle taps; details in [`host/RESULTS.md`](host/RESULTS.md)):

| Measure | Value |
|---|---|
| Accuracy with 3 boards, double taps, cross-validation on the recorded sessions (chance: 12.5 %) | 84 to 85 % on the whole table, about 98 % when the taps stay 10 cm or more from the borders between zones |
| Accuracy on another day without new taps, 3 boards, double taps | 52 to 68 % with the random forest, 47 to 63 % with the CNN |
| The same with 8 labelled taps per zone and the feature statistics of the new day | 83 to 84 % with the random forest, 74 to 86 % with the CNN. A little optimistic: the statistics also use the test taps |
| Loss from the int8 quantization | 0.3 points or less on average |
| Inference on the board, width 1, flash cache on: microphone encoder, IMU encoder, head | 71.7 ms, 8.9 ms, 0.5 ms. The outputs equal the LiteRT reference on 5 fixed inputs per part |

**Status:**

- **Measured on a board:** the acquisition firmware (two recorded sessions), the TP 5 gesture model and the time of each CNN part.
- **Tested only on the PC with recorded taps:** the single-board and two-board inference firmware and the live demonstration. The accuracy of the complete system on new taps is not measured.
- **Not implemented:** the radio link between the boards. The laptop copies the messages from one board to the other over USB. Distillation, pruning and weight clustering are tested on the PC, but the firmware does not use them ([§4](#4-course-techniques-we-apply)). Quantization-aware training is not implemented.

---

## 1. Idea

No triangulation is needed. Every location on a surface has its own vibro-acoustic **fingerprint**. A small convolutional neural network (CNN) learns to recognise it. A **second board** at the other end of the table adds spatial cues, such as the energy ratio between the boards (see [§3.1](#31-two-board-setup)). We frame the problem as **classification over zones**. The dataset labels each tap with its position on a 10 cm grid over the whole table, so we choose the zone size after the recording: 4 × 2 zones of 40 cm for the main model, 8 × 4 and 16 × 8 to measure the resolution ([`host/DATASET.md`](host/DATASET.md) §4). Regression of (x, y) is a stretch goal.

The core of the project is to **fit the model onto the microcontroller**. [§4](#4-course-techniques-we-apply) gives the techniques, with their measured effect.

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

**Result:** the microphone and the IMU give similar accuracy. The best random forest at 4 x 2 zones gives 81.6 % with the microphone, 83.0 % with the IMU and 83.6 % with both ([`host/RESULTS.md`](host/RESULTS.md), "Sensors and time differences").

---

## 2. Hardware

| Device | Role |
|---|---|
| 4× Arduino Nano 33 BLE **Sense** (nRF52840, Cortex-M4F @ 64 MHz, **1 MB flash / 256 KB RAM**) | Target: always-on sensing and inference. One board is the *main* board, the other is a *secondary* board. |
| Laptop | Power, recording, live demonstration, and copy of the messages between two boards |

Session 1 records with three Sense boards at the same time, session 2 with four ([`host/DATASET.md`](host/DATASET.md) §1).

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

This is the design. The current firmware captures both sensors continuously and runs the encoders only after a tap. It has no sleep mode, and the energy is not measured.

### 3.1 Two-board setup

```mermaid
flowchart LR
    subgraph T["Table (top view)"]
        direction LR
        A["Board A<br/>secondary"] ~~~ Z["tap zones"] ~~~ B["Board B<br/>main"]
    end
    A -- "embedding, copied over USB by the laptop" --> B
    B -- "USB serial: zone id" --> PC["Laptop"]
    PC -. "USB start-of-frame packets:<br/>shared clock" .-> A & B
```

Put the boards far apart: the further apart they are, the stronger the cues. Keep each board away from the two centre lines of the table: on a centre line, a board receives the same signal from two mirror-image taps. The deployed layout uses A (30,70), B (140,60), C (50,10) cm on an 80 x 160 cm table. In this section, B is the main board and A the secondary board, as in the two-board firmware. In the dataset, A, B and C are the names of the three boards, after their positions (`host/DATASET.md` §2).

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
     - ✅ **USB start-of-frame packets** (implemented): the boards on one USB bus receive the same packet every millisecond. No extra hardware is necessary.
     - **A wire between the boards**: a general-purpose input/output (GPIO) synchronisation pulse. Trivial and near-perfect.
     - **nRF52840 radio timestamping** (experimental): wire the RADIO address event to a TIMER capture through the programmable peripheral interconnect (PPI). This allows sub-µs synchronisation over the air. It means leaving the Arduino BLE stack (Zephyr / Embassy / bare radio). It is a good fit for the Rust track.
     - **A cue that needs no synchronisation** (idea, not tested): if the structure-versus-air arrival gap is confirmed (§1), each board measures its *own* distance to the tap. Two distances intersect as two circles. This gives a position without any synchronisation between boards.

**Fusion strategies (distributed inference / split computing):** what does A send to B? The two-board firmware uses the int8 embedding. The laptop copies each message over USB, because the radio link is not implemented. The other two strategies are not implemented.

| A sends | Payload | Trade-off |
|---|---|---|
| Raw window (50 ms @ 16 kHz, int16) | ~1.6 KB | Early fusion. Best accuracy potential, highest radio energy and latency. |
| int8 embeddings from A's two encoders | 48 B, in a message of 64 B | **Split computing**: each board runs the extractor and B runs the fusion head. |
| Per-zone probabilities (int8) | ~9 B | Late fusion. Cheapest, least expressive. |

The three-board layout supports 2D spatial cues. The boards share the clock of the USB start-of-frame packets. Session 2 used it. In one take of 15 minutes, the fit residual of the clock difference between two boards was 0.9 us rms. The check with taps between two boards side by side ([`host/DATASET.md`](host/DATASET.md) §2) has no recorded result. Session 1 has no sync data and uses the host arrival time, with a precision of about 0.1 ms.

### 3.2 Model architecture

This section describes the first design, written with Keras (`host/src/touchwood/model.py`). The deployed model is its PyTorch version (`host/src/touchwood/torch_cnn.py`): the same encoders, and a head that also takes the time differences between the boards. At width 1, the single-board model has 8 904 weights and biases, the two-board model 10 504. The teacher, the distillation and the nearest-prototype calibration are not implemented.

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

- **Student** (first design, two boards): about 12 k parameters (audio encoder 6 k, IMU encoder 2 k, head 3.5 k). The notebook trains it on synthetic data and exports it to int8. That is about 11 KB of int8 weights for the whole pipeline.
- **Downsampling in the depthwise blocks** is an `AveragePooling2D((1, 2))` after a stride-1 depthwise conv, because TensorFlow cannot train a `DepthwiseConv2D` with unequal strides like `(1, 2)` on CPU.
- **Per-board normalisation:** each board normalises its window by its own peak, so it can run its encoder alone. The peak is kept as a `loge` feature, so the head still sees the energy ratio between boards.
- **Training strategy** (`host/notebooks/02_training.ipynb`): **joint end-to-end training**, plus auxiliary per-branch classifiers and *branch dropout* (randomly zeroing a whole modality or board) against modality competition. This also makes the head robust to a missing board. We freeze the encoders only for few-shot calibration on a new session, for fair comparisons of fusion strategies and for part-by-part compression. On synthetic data, calibrating with 5 taps per zone: frozen encoders reach 99.9 %, versus 96.5 % with everything unfrozen, because the unfrozen model overfits.
- **Teacher** (first design, not implemented; the tested teacher is the CNN with 4 boards and width 2, see [§4](#4-course-techniques-we-apply); trained on a PC, a personal computer, or on a Jetson): the same structure, 4-8× wider and deeper, with residual connections. It could take a spectrogram as input and early-fuse the raw data of both boards. The student would then learn from it by distillation.
- **Calibration variant** (planned, not implemented): the same extractors, with an embedding normalised in the L2 norm and nearest-prototype classification instead of the last Dense layer.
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

The measured steps, for three boards (A, B and C) with the microphone and the IMU.

| Model | Accuracy, whole table / 10 cm from the borders | Weights and biases | `.tflite` files | Arena on the board | Time on each board |
|---|---|---:|---:|---:|---:|
| CNN, width 2, float32 (PC) | 84.6 / 98.6 % | 26 264 | not applicable | not applicable | not measured |
| CNN, width 2, int8 | 84.5 / 98.4 % | 26 264 | 53 816 B | 37 352 B | 200.6 ms |
| CNN, width 1, float32 (PC) | 84.3 / 98.3 % | 12 104 | not applicable | not applicable | not measured |
| CNN, width 1, int8 | 84.1 / 98.2 % | 12 104 | 35 336 B | 21 288 B | 80.7 ms |

- The accuracy is for double taps. It is the mean of 6 configurations with 3 or 4 boards ([`host/RESULTS.md`](host/RESULTS.md), "Accuracy of the int8 model"). The other columns are for the configuration with boards A, B and C.
- The arena is the sum of the three parts. The time is one microphone encoder and one IMU encoder with the flash cache on. The head adds 0.5 ms on the main board ([report](host/results/board-benchmark/20261215-171755-0bacce901d24d6ec.md)).

| Technique | State |
|---|---|
| Efficient architecture: 1D CNN, depthwise-separable convolutions | Done |
| Smaller width (0.5, 1, 1.5, 2, 3 and 4) | Done: the firmware uses width 1 |
| Post-training quantization, full int8 | Done: accuracy on every fold, exact outputs on the board for 5 fixed inputs per part |
| Deployment with nanoglia | Done for the CNN parts. The complete pipeline has not run on a board |
| Classical baselines: random forest, logistic regression, support vector machine, k-nearest neighbours, covariance matrices | Done |
| Ablation by board (all 15 subsets) and by sensor (microphone, IMU, both) | Done |
| Split computing: the secondary board sends a 64-byte message with its embeddings to the main board | Implemented over USB, tested on the PC with recorded taps |
| Fusion of raw signals or of probabilities, comparison of the radio cost | Not done |
| Knowledge distillation | Tested with a teacher with 4 boards and a student with 1 board: no clear gain ([report](host/results/compression/report.md)) |
| Structured pruning | Tested on the first two convolutions of the audio encoder: worse than the same small model trained from the start with the same training |
| Quantization-aware training | Planned as a short control. Post-training quantization loses 0.3 points or less, so the possible gain is small |
| Energy per inference | Planned. It needs a board and a current measurement |
| Magnitude pruning and weight clustering | Tested: a smaller compressed file, and no gain in accuracy against a control with the same training |
| Second training of the same model, with a lower learning rate | Tested: 82.0 to 86.4 % on the whole table in session 2 (int8, 3 seeds). On another day, it helps in both directions only with calibration taps in the training. The firmware does not use it |
| Low-rank factorisation (SVD, singular value decomposition) | Not planned: the dense layers take less than 1 % of the time |
| Comparison with TensorFlow Lite Micro, a Raspberry Pi and a Jetson | Not done |

[`memo/techniques.md`](memo/techniques.md) gives the reasons for each decision.

---

## 5. Roadmap

| Step | State |
|---|---|
| Stream the microphone and the IMU of several boards, with a shared clock | Done |
| Record the first sessions | Done: session 1 (3 boards, 256 taps) and session 2 (4 boards, 1665 knuckle taps) |
| Feasibility: about 90 % on 4 x 2 zones | Reached with 2 boards or more, only for taps 10 cm or more from the borders between zones |
| Compare the models, the boards, the sensors and the zone sizes | Done ([`host/RESULTS.md`](host/RESULTS.md)) |
| Transfer to another day | Measured. A new installation needs calibration taps |
| Time of the CNN parts on the board | Done |
| Inference firmware for one board and for two boards | Written and tested on the PC. Not tested on a board |
| Live demonstration on the laptop | Written and tested on recorded takes. Not tested on boards |
| Session 3: new mounting, calibration, live demonstration | Procedure in [`LAB_SESSION.md`](LAB_SESSION.md). No result in the repository |
| Radio link between the boards | Not started |
| Width and int8 quantization | Done |
| 1. Distil a 4-board teacher into the single-board model. Compare with the same model without a teacher, on the same folds | Done: no clear gain |
| 2. Prune channels of the first two audio convolutions. Compare with a model of the same cost trained from the start | Accuracy done: no gain. The time needs a board |
| 3. Magnitude pruning and weight clustering: accuracy and compressed size | Done |
| 4. Quantization-aware training, compared with post-training quantization | Not started. Low priority |
| 5. Measure the energy of an inference and of the continuous capture | Not started. Needs a board and a current measurement |
| Demonstration on the Raspberry Pi | Not started |
| Robustness: moved objects, another person | Not started |
| Report (5 pages at most), presentation (15 minutes with a demonstration) and optional video | Due on 7 January 2027, 16:00. The reasons for the choice of techniques are written ([`memo/techniques.md`](memo/techniques.md)). The rest is not started |

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| IMU signal too weak for direction | Lighter surface, knuckle taps, piezo plan B, accept a microphone-only model |
| Fingerprint drift (objects on table, board moved) | Varied data, augmentation, few-shot calibration (stretch) |
| Microphone / IMU synchronisation (different rates, I²C latency) | Align both windows on the detected onset; use the IMU FIFO (first in, first out) buffer |
| Synchronisation between boards too poor for TDOA (BLE jitter ~ms) | Rely on energy ratio and fingerprints, which only need coarse synchronisation; for the dataset, a synchronisation from the USB start-of-frame packets (a GPIO wire as fallback); radio timestamping as a stretch goal |
| BLE link adds latency or drops packets | Late fusion fallback (B decides alone if A's message is late); measure the end-to-end latency |
| Model already tiny, so little left to compress | Start from a deliberately large teacher; report the full trade-off curve |
| nanoglia lacks an operator we need | Design the model within its operator set (§7); add the kernel to nanoglia (custom backend); TFLite Micro as fallback |

---

## 7. Firmware (Rust)

Lives in [`firmware/`](firmware/), a Cargo workspace with five crates: `board` (shared board support), `acquisition` (data collection), `inference` (tap zones), `gesture` (TP 5) and `benchmark` (time of the CNN parts). Full details in [`firmware/README.md`](firmware/README.md).

- **Stack:** Embassy (`embassy-nrf` 0.11, async), `embassy-usb` (CDC-ACM serial), nanoglia (`.tflite` loaded at run time, CMSIS-NN kernels).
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

**Measured on the board** (15 December 2026, flash cache on, CMSIS-NN at `-O2`):

- The first two convolutions of the microphone encoder take most of the time at width 1: 12.2 ms and 29.8 ms of 71.7 ms.
- A direct kernel for the first convolution (9 taps, 1 input channel) decreases the encoder from 71.7 ms to 67.4 ms at width 1. It is an experiment and nanoglia does not include it ([report](host/results/board-benchmark/direct/20261215-172537-0bacce901d24d6ec.md)).
- The three parts of the single-board CNN need 21 357 B of arena on the PC. The firmware reserves 32 KB.
- `inference` uses about 168 KB of the 960 KB of flash. A new operator in the model needs its `op-*` feature in `firmware/inference/Cargo.toml`.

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
LAB_SESSION.md           order of the last lab session (session 3)
firmware/                Rust, runs on the Nano 33 BLE Sense (Cargo workspace)
  board/                 pins, power-up, USB serial, bootloader entry, IMU driver, shared clock
  acquisition/           streams the microphone and the IMU over USB for dataset collection
  inference/             tap detection, int8 CNN with nanoglia, zone over USB (one or two boards)
  gesture/               TP 5: IMU gestures with nanoglia (side test of the stack)
  benchmark/             time and memory of the CNN parts on the board
  emulation/             the same kernels in a Cortex-M4F emulator (separate workspace)
  scripts/flash.sh       cargo runner: objcopy + 1200 baud touch + bossac
memo/                    material for the memo and the presentation
host/                    Python, runs on the PC (uv project)
  RESULTS.md             all measured results
  DATASET.md             recording procedure
  src/touchwood/         shared code: protocol, synchronisation, taps, dataset, models, export
  scripts/               recording, sweep, training, export, checks, live demonstration
  cluster/               Slurm jobs of the model sweep
  inference-check/       runs the pipeline of the inference firmware on the PC
  nanoglia-check/        runs one exported model part on the PC
  firmware-export/       separate Python environment for the PyTorch to LiteRT export
  notebooks/             first exploration, before the sweep
  results/               reports and figures
  data/raw/              recordings: session 1 is in the repository, git ignores the others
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
