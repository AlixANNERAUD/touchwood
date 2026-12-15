# Last lab session

The order of the last 3-hour lab session with the boards and the table, in which we record session 3. Each step points to the full procedure. The shell blocks have no comments: zsh without `interactivecomments` reads a `#` as an argument. Replace the upper-case words (`CHIP_B`, `SESSION3` and others) with the real values.

The boards cannot leave the lab. Everything that needs a board happens in these 3 hours. Everything else is ready before. The CNN is the convolutional neural network of the project. LiteRT is the TensorFlow Lite runtime that gives the reference outputs.

## Before the session

On the laptop that goes to the lab, from the repository root:

```sh
git pull
mise run doctor
(cd host && uv sync --extra cpu)
(cd firmware && cargo build --release -p acquisition)
(cd firmware && cargo build --release -p benchmark)
(cd firmware && cargo build --release -p inference)
(cd firmware && cargo build --release -p inference --features pair-secondary)
(cd firmware && cargo build --release -p inference --features pair-main)
(cd host && cargo test --release --manifest-path inference-check/Cargo.toml)
(cd host && PYTHONPATH=src uv run --project firmware-export --group export python -c "import ai_edge_litert, litert_torch, torch")
ls host/data/raw host/data/live
```

- `mise run doctor` must report nothing missing.
- Build each crate alone, as `cargo run -p` does: one build of several crates unifies their features and does not prepare the binaries that are flashed.
- The `firmware-export` environment is large (about 1 GB). Create it before the session, not on the lab network.
- `host/data/raw` must hold `20261201_table1_s1` and `20261208_table1_s2`. `host/data/live` must hold `model_ABC.joblib` and `model_ABCD.joblib`. If a model is missing, run `uv run python scripts/live_demonstration.py --train --data data/raw --boards ABC` from `host/`: about 2 min for ABC, several minutes for ABCD.
- Take paper to write the chip identifier of each board, and tape, a marker and a tape measure (`host/DATASET.md` §1).

## Timeline

Two people work in parallel during the setup: one mounts the boards, the other runs the benchmark.

| Time | Step | Procedure |
|---|---|---|
| 0:00-0:45 | Mount the four boards, flash `acquisition`, identify, sync check, coupling check. In parallel, at the start: the benchmark on one board (about 10 min) | `host/DATASET.md` §4.3, step 1, and `firmware/README.md`, "benchmark" |
| 0:45-1:45 | Record session 3: calibration, double taps, passes (label each pass after its take), noise | `host/DATASET.md` §4.3, steps 2 to 5 |
| 1:45-2:00 | `NOTES.md` and backup to the cluster | `host/DATASET.md` §4.3, step 6 |
| 2:00-2:30 | Live demonstration on the laptop, filmed | `host/README.md`, "Live demonstration" |
| 2:30-2:55 | Train the two-board CNN (boards A and B) with session 3, flash the two roles, run the relay, filmed. Fallback: the single-board CNN on the board at B | `firmware/README.md`, "inference: two boards find the zone together", "Lab procedure" |
| 2:55-3:00 | Spare time | |

The plan has almost no margin. If time runs short, keep this priority: the session 3 recording and its backup, then the benchmark, then the live demonstration, then the CNN on the boards. The recording is the only result that no other step can replace.

## 1. Benchmark (one board, before its mounting)

From the repository root, with one board plugged in:

```sh
mise run benchmark
```

The report goes to `host/results/board-benchmark/`. It gives the time of each part with the flash cache off and on, and it compares the outputs with LiteRT. A `MISMATCH` status in the report means that the board kernels differ from the PC: write it down, and do not trust the self-test of the single-board firmware until it is understood.

## 2. Mount, record and back up session 3

Follow `host/DATASET.md` §4.3, steps 1 to 6. Points that matter for the later steps:

- Put the A sticker on the board at (30, 70) cm and the B sticker on the board at (140, 60) cm. Write their chip identifiers: they are `CHIP_A` and `CHIP_B` for step 4.
- Record the 8 calibration takes first (`--step 4 --offset 1,1 --taps 8`). The session 3 analysis and the single-board training both use them.
- Record only four-board takes into the session folder. A take with one board breaks the loading of the session.
- Label each continuous pass with `label_sequence.py` right after its take (step 4). The labels files go into the session folder, so do it before the backup.
- Back up (step 6) before the demonstrations, and check the file count on both sides.

## 3. Live demonstration

The boards keep the `acquisition` firmware. From `host/`, set `PORTS` as in `host/DATASET.md` §4.3 (it is already set if the same terminal recorded the session), then:

```sh
uv run python scripts/live_demonstration.py --boards ABCD --calibration 8 --refit --ports "$PORTS" --csv data/live/session.csv
```

- Use `--boards ABC` and three ports if board D gives problems.
- Tap the 64 calibration taps as the window asks. Wait for the line `the models are fitted again` before you film.
- Terminal commands: `q` stops, `u` removes the last calibration tap, `f` ends the calibration, `r` restores the calibration statistics, `s` prints the counters.

## 4. CNN on the boards

**Two boards (first choice).** The boards at A and B classify a tap together. All the computation runs on the two boards, and the laptop only copies the messages of one board to the other. Follow `firmware/README.md`, "inference: two boards find the zone together", "Lab procedure". From `host/`, it trains on the taps of the boards A and B of session 3 and of session 2 (about 3 minutes), exports the model, writes the self-test files, and runs the self-tests on the PC with `cargo test`. Flash only if `cargo test` passes. Then, from `host/`:

```sh
cd ../firmware
BOARD=CHIP_A cargo run --release -p inference --features pair-secondary
BOARD=CHIP_B cargo run --release -p inference --features pair-main
cd ../host
uv run python scripts/pair_relay.py --log data/live/pair.log
```

Check `selftest=ok`, `cache=on` and `sync=on` in the lines of both boards. Spread the first 64 taps over the 8 zones: they set the statistics, which then stay fixed. The boards at C and D are not used: they can stay plugged in with `acquisition`.

**One board (fallback).** If the two boards give no `tap` lines after 5 minutes (no `sync=on`, taps that do not match, a failed self-test), use the single-board firmware on the board at B. Follow `firmware/README.md`, "inference: one board finds the zone of a tap", "Lab procedure", from "Train with session 3" (about 2 minutes of training). Then, from `host/`:

```sh
cd ../firmware
BOARD=CHIP_B cargo run --release -p inference
PORT=/dev/serial/by-id/usb-touchwood_touchwood_inference_CHIP_B-if00 mise run monitor
```

Check `selftest=ok` and `cache=on` in the `status` line, and spread the first 64 taps over the 8 zones.

The touchwood firmware replaced the sketch that the lab had on the boards. The Arduino bootloader is kept, so the Arduino IDE can flash any sketch again. Ask the lab staff whether they need the boards restored.

## After the session

From `host/`, run the session 3 analysis (`host/README.md`, "Test a new installation with session 3"):

```sh
uv run --extra cpu python scripts/session_transfer.py --data data/raw \
    --session-three SESSION3 --boards ABC,ABCD --draws 1 --workers 4 --cnn-width 2 \
    --output "$HOME/.cache/touchwood-scratch/session-three"
```

It takes about 15 minutes. Check the printed calibration stamps. If a warning says that the calibration ended early, read `host/README.md` about `--last-calibration-stamp`.
