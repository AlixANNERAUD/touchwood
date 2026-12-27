# Dataset recording procedure

How to record the touchwood dataset, step by step. Follow it to the letter: most dataset problems come from small inconsistencies between sessions that nobody wrote down.

**Vocabulary**

- **Session**: one physical setup (a surface, the board positions, a day). Its folder is `data/raw/<session>/`. The test set is a *held-out session*, so a session must be internally consistent. A session is never mixed with another one.
- **Point**: one marked tap position on the table, `p<column>_<row>`, from `p00_00` to `p15_07`.
- **Take**: one continuous recording of one point (or of noise) by all boards at once.
- **Zone**: a group of points that the model treats as one class. We choose the zones *after* the recording (§4).
- **Operator**: the person who taps. It is the value of `--operator`.
- **IMU**: inertial measurement unit, the accelerometer and gyroscope of the board.

```mermaid
flowchart LR
    P["Prepare once<br/>(§1)"] --> S["Set up the table<br/>(§2)"] --> R["Record a session<br/>(§3)"] --> Q["Check quality<br/>(§5)"] --> B["Back up<br/>(§6)"]
    Q -- "bad take" --> R
```

**Design.** We record the dataset once, and we choose the precision and the board configuration afterwards.

- Each tap has the label of its point. The points are the centres of 10 cm squares over the whole table, so they can be merged into zones of 10, 20, 40 or 80 cm (§4).
- Three boards record every tap at the same time. Any subset of 1, 2 or 3 boards can then be tested without a new recording.

---

## 1. Before the first session (once)

**Equipment**

- 3× Arduino Nano 33 BLE **Sense**, all Rev1 (LSM9DS1). Name them **A**, **B** and **C**.
- 3 USB data cables (not charge-only), long enough to reach the near side of the table from the computer. Use a powered USB hub when needed.
- Laptop with this repository (`host/` environment synced, `firmware/` builds).
- Masking tape (about 40 m) and a marker, a tape measure, a set square, thin double-sided tape or Blu-Tack, and gaffer tape for the cables.

**Flash and identify the boards.** Plug in one board at a time. `cargo run` flashes the only
board plugged in. `flash.sh --list` shows its chip identifier: to flash it again later among
other boards, put `BOARD=` and the identifier before `cargo run`. Its `/dev/serial/by-id/` name
ends with its chip identifier. The shell blocks of this file have no comments, because zsh
without `interactivecomments` reads a `#` as an argument.

```sh
cd firmware
cargo run --release -p acquisition
scripts/flash.sh --list
ls -l /dev/serial/by-id/
cd ../host
uv run python scripts/record.py --session _check --label noise_check --seconds 3
```

- The firmware gives each board a USB name with its chip identifier, for example `/dev/serial/by-id/usb-touchwood_touchwood_acquisition_969305309bfdddb5-if00`. This name does not change with the order of plugging.
- Put a sticker **A**, **B** or **C** on the board. Write its `by-id` name in the session notes. Use these names in `--ports`, never `/dev/ttyACM*` (§3.1).
- The `record.py` command prints the info frame. It shows `id=` and the IMU, which gives the **board revision** (`LSM9DS1` = Rev1, `BMI270` = Rev2). Write the revision in §2 of the README at the repository root. Then delete `data/raw/_check`.

> ⚠️ The firmware streams the IMU on Rev1 boards only (LSM9DS1). A Rev2 board (BMI270) records audio only: its info frame says `imu_fs=0`. Use the three Rev1 boards for every session.

**Choose the board orientation** (once, with one board). Fix the board under the table. Record 10 taps around it with the components towards the wood, then 10 taps with the components away from it:

```sh
uv run python scripts/record.py --session _orientation --ports A=<by-id name> --label noise_orientation_down --seconds 20
uv run python scripts/record.py --session _orientation --ports A=<by-id name> --label noise_orientation_up --seconds 20
```

Keep the orientation with the larger and cleaner taps, and use it for all boards in every session. Then move `data/raw/_orientation` out of `data/raw`. The `noise_` prefix keeps these takes out of the training data.

---

## 2. Setting up the table

The first session was `20261201_table1_s1`. Board identifiers were A `969305309bfdddb5`, B `13623e9c24daa05e`, and C `2c793daf48495e48`. All three boards were Rev1 (LSM9DS1).

The table is 80 × 160 cm: 160 cm wide and 80 cm deep, as seen by the operator, who sits at a long side. Coordinates are in cm from the **far left corner**: x goes to the right, y goes towards the operator.

**Tap points.** Divide the whole table into 10 cm squares: 16 columns and 8 rows. The point `p<column>_<row>` is the centre of a square, at x = 5 + 10 × column and y = 5 + 10 × row.

1. Stick masking tape along the 15 lines x = 10, 20, ..., 150 and the 7 lines y = 10, 20, ..., 70. Use the set square to keep them square to the table edge.
2. Write the column numbers (`00` to `15`) along the far edge and the row numbers (`00` to `07`) along the left edge.
3. Do not tape over the centre of a square: the operator taps there.

**Boards.** Fix the boards under the table at these positions. Session 1 has A, B and C only. From session 2, board D is added. A, B and C keep the same positions in all sessions, so the taps of every subset of A, B and C can be pooled or compared across sessions:

| Board | Position (x, y) | Where |
|---|---|---|
| A | (30, 70) | operator side, left |
| B | (140, 60) | operator side, right |
| C | (50, 10) | far side, left |
| D | (110, 10) | far side, right (from session 2) |

The names A, B, C and D are positions, not physical boards. The boards are borrowed and can change between sessions. Each take records the chip identifier of each board in its info frame (`info` field of the `.npz` file).

Approximately to scale, seen from above: the character at index i (from 0, after the left border) is at x = 5 i cm (`.` = tap point, about 5 cm off, `x` = centre of the table):

```
                  (far side)
+-------------------------------+
|. . . . . . . . . . . . . . . .|
|          C           D        |
|. . . . . . . . . . . . . . . .|
|                               |
|. . . . . . . . . . . . . . . .|
|                               |
|. . . . . . . . . . . . . . . .|
|                x              |
|. . . . . . . . . . . . . . . .|
|                               |
|. . . . . . . . . . . . . . . .|
|                            B  |
|. . . . . . . . . . . . . . . .|
|      A                        |
|. . . . . . . . . . . . . . . .|
+-------------------------------+
                (operator side)
```

**Why this layout.** The model chose A (30,10), B (140,20), C (50,70). The boards were glued as the mirror across y = 40, at A (30,70), B (140,60), C (50,10). This mirror has the same scores because the geometric model is symmetric.

- **One board.** The table is symmetric about its two centre lines, x = 80 and y = 40. A board on a centre line receives the same signal from two mirror-image taps. Each board is 20 cm or more from both lines.
- **Two boards.** The model assumes that timing and energy give the distance from each board to the tap. The timing needs the synchronisation below; a model with energy only was not checked. Two distances give two positions, mirror images across the line through the two boards. So a pair is ambiguous where its mirror images fall on the table. Here, 36 % of the table on average, against 73 % for a centre board with three boards at the edge midpoints.
- **Three boards.** Three distances give one position. The resolution score is the 10th percentile of the separation in distance space of neighbouring points.

**Why D at (110, 10).** The setup records training data to choose the board subset with the best accuracy for its number of boards, so the positions must give good subsets of 1, 2, 3 and 4 boards. The layout score J of `scripts/board_layout.py` (see its docstring) gives the same weight to each subset size. With A, B and C fixed, the script scored every free crossing of the 10 cm grid for D. The best crossings are (110, 10), (120, 10) and (100, 10): the far side of the table, right of the centre, has no board. With D at (110, 10), J is 3.17. The best layout of four boards that the random search found from scratch scores 3.21, with boards at (30, 10), (130, 10), (110, 70) and (50, 70). The difference is about 1.4 %. Moving A, B and C would lose more than this: the taps of session 1 could not be pooled with the new taps for the subsets of A, B and C, and the learning curve of session 1 shows that every model still gains from more taps. With D, the resolution of the four boards is 10.5 cm. The mean resolution of the four subsets of three boards is 8.6 cm, against 8.5 cm for A, B and C alone.

The model ignores the vibration modes of the table, the legs and the attenuation in the wood. It ranks layouts. It does not predict accuracy. The search is random: with its default 8 restarts it finds this layout.


- **Legs and frame.** Keep each board 10 to 15 cm away from a leg or a crossbar: they damp the vibrations. If a position is too close, move the board to the next free crossing, and write the new position down. The layout then differs from the scored one: run `scripts/board_layout.py` with the new positions to compare.
- Fix the boards **rigidly**: thin double-sided tape or Blu-Tack, pressed hard. Thick foam tape damps the vibrations.
- Use the **same orientation** for all boards (§1).
- **Draw the outline** of each board with a marker, so it can be put back in the same place.
- **Tape the USB cables** along the underside of the table to a leg. A cable swinging or rubbing makes noise and shakes the board.

Three boards give 3 single boards, 3 pairs and 1 triple. Four boards give 4 single boards, 6 pairs, 4 triples and 1 group of four.

The 4 points around each board are 7 cm from it. Their taps can be very loud: `record.py` reports clipping (§5).

**Measure and write down** (it goes into `--layout`): the material and thickness of the table, the position of each board, and the position of the legs.

**Synchronisation.** The time difference of arrival (TDOA) between boards needs clocks aligned to tens of microseconds. USB data arrives with a jitter of about one millisecond, so the firmware does not use the arrival time. All devices on one USB bus receive the same start-of-frame (SOF) packet every millisecond, with the same 11-bit frame number. A hardware timer in each board records when each SOF packet and each audio block end happen, and the firmware sends both times in a sync frame (`sync_*` fields of the `.npz` files). `touchwood/sync.py` fits the clock of each board with them and gives the time of any sample on the shared clock of the host, in milliseconds. It needs no extra hardware. Rules and limits:

- Plug all the boards into the **same USB bus**: the bus that `lsusb -t` shows under one root hub. Two buses have two frame counters. On a host with an EHCI controller, the full-speed devices on its root ports go to companion controllers, and each companion controller has its own frame counter: check in `lsusb -t` that all the boards are under the same one. With a hub, plug all the boards into the same hub, or all into ports of the computer. A hub can add a delay and a jitter. They should be the same for the boards on that hub, and different from a board on another port. This was not measured (a hub with one transaction translator per port can have one delay per port): check it with the procedure below.
- Session 2 used the USB start-of-frame sync on four boards. The check below, with taps between two boards side by side, has no recorded result. Session 1 has no sync data and uses host arrival time, with about 0.1 ms accuracy.
- Precision: the timer step is 62.5 ns. The jitter of the SOF packets of the host controller sets the rest. The fit uses 62.5 sync frames per second, so a take of 30 seconds averages about 1900 of them. `record.py` prints a warning if the spread of the SOF times is above 50 us, if the fit rejects more than 2 % of the sync frames, or if a microphone overrun lost audio blocks. `load_recordings` sets `t_<board>` to NaN for a take whose fit is not reliable or whose boards are not aligned. The unit tests recover the time difference to 5 us on simulated boards.
- `load_recordings` returns `t_<board>`, the time of each tap on the shared clock, in milliseconds (origin different for each take: use differences between boards). In a guided take and in a labelled take, `taps.pick_onset` gives each onset a sub-sample resolution. A guided tap where the picker fails is an exception (§4.1). In the other takes, the onset detector works in blocks of 2 ms, so `t_<board>` has that resolution. `scripts/sync_check.py` refines a difference by cross-correlation of the waveforms.

**Check the synchronisation** (once per setup, and after any change of the cables or the hub):

1. Put two boards side by side on the table, touching each other, with the same orientation. Plug them in the way that you will use for the session.
2. Record 20 taps on the line between the two boards, at an equal distance from both: `uv run python scripts/record.py --session <name>_sync --ports A=...,B=... --label sync_check --seconds 40`. Tap about once per second, with an irregular pause of 0.7 to 1.5 seconds between taps (a regular rhythm makes the matching of the taps ambiguous).
3. Run `uv run python scripts/sync_check.py --session <name>_sync --take sync_check_<stamp>`.
4. Read the result. The fast jitter of the SOF times (`usb jitter us`) should be a few microseconds and not more than 50 us. The residuals of the SOF fit (`usb rms us`) are a few microseconds in a short take, but reached 92 us in a take of 15 minutes measured on 8 December 2026: the host frame clock drifts slowly, the same for all boards, so the drift cancels in the time differences (0.9 us rms on the difference of the two boards). The difference of each tap between the two boards must be close to zero (a few tens of microseconds, because of the exact tap position) and stable, with a standard deviation below 30 us. A taps-to-taps spread of one millisecond or more, or a bias that changes from one take to the next, means that the synchronisation does not work (hub, two controllers, firmware not flashed). Then tap close to one board: the difference must move by the extra distance divided by the wave speed in the table.

---

## 3. Recording a session

### 3.1 Start

The three boards must be listed in `/dev/serial/by-id/`. The session name is
`<date>_<surface>_<setup>`.

```sh
cd host
ls -l /dev/serial/by-id/
SESSION=20261210_table1_s1
ID=/dev/serial/by-id/usb-touchwood_touchwood_acquisition
PORTS=A=${ID}_969305309bfdddb5-if00,B=${ID}_13623e9c24daa05e-if00,C=${ID}_2c793daf48495e48-if00
```

- Use a new `SESSION` name whenever the setup changes: another day, boards re-glued, another surface.
- The **first** command of a session also records its metadata:

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --operator alix \
    --points 16x8 --taps 10 --condition finger \
    --surface "table 80x160 cm, <material>, <thickness> mm" \
    --layout "A (30,70), B (140,60), C (50,10); table 80x160 cm; points 16x8, pitch 10 cm, first point (5,5); legs at ..."
```

The script shuffles the order of the 128 points. For each point, it waits for **Enter**, records until it has heard 10 taps (or 45 s at most), prints a quality line, and asks **[k]eep / [r]edo / [s]kip**. A continuous take can be labelled offline with `host/scripts/label_sequence.py`, as in session 1. Use `host/scripts/recover_take.py` after a crash. Record noise takes in each new session.

Each board writes a `.partial` journal while a take runs. The journal stores complete decoded serial frames with their host arrival time. The writer flushes and synchronises the file about every 0.25 seconds, so a sudden power loss can lose at most the current short interval. A normal save writes the `.npz` files before it removes the journals.

The first Ctrl-C stops the take and saves it. Guided mode shows the quality line and the keep, redo or skip prompt, then asks whether to continue the session. A second Ctrl-C exits without saving the take. Its `.partial` journals remain for recovery. Run `uv run python scripts/recover_take.py --session <name>` after the process has stopped. Recovery ignores a lock whose process no longer runs. It refuses live locks or existing output files unless `--force` is given. A process number can be reused: if no `record.py` runs and recovery still reports a live lock, use `--force`. Run only one `record.py` or `recover_take.py` per session at a time: both rewrite `takes.csv`.

### 3.2 How to tap

- **Tap on the centre of the square**, within about 1 cm. The point label is the position: a tap elsewhere has a wrong label.
- **About one tap per second, with irregular intervals.** Irregular intervals let the recordings of the boards be aligned automatically.
- Within a take, use **one tap type only**, the one given by `--condition` (`finger` = fingertip, `knuckle` = knuckle). Use a natural, medium force, and vary it a little.
- **No double taps.** If one happens, finish the take and redo it (`r`).
- **Hands off the table between taps**, including the other hand. Do not lean on the table, and keep the table empty unless the condition says otherwise.
- Keep quiet during a take: no talking, no typing on the laptop if it sits on the same table. Put it on another table if possible.

### 3.3 Takes of a session (about 75 min)

Every command also needs `--session $SESSION --ports $PORTS --operator <name>`.

| # | Options | Takes |
|---|---|---|
| 1 | `--points 16x8 --taps 10 --condition finger` | 128 points × 10 taps |
| 2 | `--points 16x8 --taps 5 --condition knuckle` | 128 points × 5 taps |
| 3 | `--label noise_silence --seconds 30 --condition none` | nobody touches anything |
| 4 | `--label noise_speech --seconds 60 --condition none` | people talking around the table |
| 5 | `--label noise_objects --seconds 60 --condition none` | putting down and picking up a cup, a phone, a pen; sliding a sheet of paper |
| 6 | `--label noise_typing --seconds 60 --condition none` | typing on a keyboard set *on* the table |

The `noise_*` takes are not points, and `load_recordings` skips them. They are kept to measure the **false triggers** of the tap detector and to train a "not a tap" class later. No code does this yet.

---

## 4. Dataset plan and use

### 4.1 Zones and board subsets

One recording gives several precisions and several board sets.

**Zones.** `touchwood.dataset.merge_points` relabels the points into zones of a coarser grid. Zones are numbered row by row from the far left, like the points. Each zone contains the taps of all its points, so the model learns the whole zone, not one spot.

| Zones | Zone size | Points per zone | Use |
|---|---|---|---|
| 2 × 1 | 80 cm | 64 | sanity check (left or right half) |
| 4 × 2 | 40 cm | 16 | main model, 8 zones |
| 8 × 4 | 20 cm | 4 | 32 zones |
| 16 × 8 | 10 cm | 1 | the finest resolution; also (x, y) regression |

```python
raw, labels = load_recordings(Path("data/raw"), boards=("A", "C"))  # any subset of A, B, C
raw, zones = merge_points(raw, labels, points=(16, 8), zones=(4, 2))
inputs = prepare(raw, boards=("A", "C"), use_imu=False)
```

`load_recordings` also reads a continuous take when `<label>_<stamp>_labels.csv` or
`<label>_labels.csv` is next to its NPZ files.
The CSV supplies the point label and the refined onset sample for each board. The loader cuts the
audio window from that onset and returns point labels in the `labels` list. It cuts a 100-sample IMU
window with a four-sample pre-roll from the IMU sample nearest the audio onset when all IMU
timestamp fields are present. A tap without a complete IMU window gets a NaN window. A board
without any IMU data has no `imu_<board>` field and remains loadable. `prepare(..., use_imu=True)`
uses these windows. Set `min_confidence="medium"` or `min_confidence="high"` to drop lower-confidence
labelled taps. The default keeps all taps.

Each tap has a `group` (the session), `take_label` and `take_stamp` from its file name.
The loader reads `condition` from the row with that label and stamp in the session's `takes.csv`.
A missing row or empty condition gives `unknown`. The `confidence` field has the label grade.
Guided taps and labelled taps without a grade use `ungraded` and pass all confidence thresholds.
Two consecutive rows for the same square form a pair if they are the only two in that run.
A guided take with a point label follows the same rule on its detected taps: a take with exactly
two taps (recorded with `--taps 2`, one natural double tap) forms one pair, and any other tap
count forms none (see §4.3).
`tap_pair` stores the zero-based index of the first row in the take's labels file, or `-1` for
an unpaired tap. The loader assigns pair indices before it filters taps.
Point and zone classes describe location. Tap conditions are available as metadata.

The loader uses sync frames for `t_<board>` when they are valid. Without sync frames, it uses the
lower-envelope fit of `audio_host_time` against sample index. `time_source` gives the source for
each tap: `sync_frames`, `host_arrival_time`, or `unavailable` when the boards of the take share
no usable clock.
Sync data has priority. The host fit has about 0.1 ms local precision, but its residual wanders by
up to 0.7 ms in this take and reaches about 1.4 ms on the IMU, or about 1.3 IMU samples at 952 Hz. A take
with a gap in its audio sequence or IMU frame sequence is rejected with a message.
Older takes without `sync_block` cannot expose a hidden microphone overrun. Their host-time fit
uses the contiguous audio sequence and can shift taps after such an overrun.
The loader rejects the IMU windows of a board in a take with a recorded FIFO overrun: these taps
get NaN IMU rows and `imu_valid` False, and the default `drop_invalid_imu=True` drops them with
their audio. The other takes keep their IMU data. The same rule applies to a take without IMU data on a board that has IMU
data in other takes: by default, its taps are dropped. Load such data with `drop_invalid_imu=False`,
or with a board subset, to keep its audio.
The IMU timestamp is the newest returned sample time. The FIFO read adds 0 to 1 ms of timing
uncertainty, so the loader maps it to `imu_frame_seq + imu_frame_len - 1`.

**Board subsets.** `load_recordings(boards=...)` loads the given boards and keeps a tap only if all of them heard it. Configurations worth comparing:

| Boards | Configurations |
|---|---|
| 1 | each board alone |
| 2 | along the operator edge (A + B), across the table on the left (A + C), or diagonal (B + C) |
| 3 | all three boards |

**Current limitations of the loader.**

- A continuous take needs its labels CSV beside the NPZ files. Other takes use automatic onset detection.
- A guided take is a take with a point label (`pNN_NN`) and sync frames on every board. The loader refines its onsets with the picker of `label_sequence.py`. If the picker finds no onset on one board of a tap, all the boards of that tap keep the 2 ms onsets of the detector. The loader prints the number of these taps. The picker finds no onset when the 2 ms onset is less than 50 ms after the start of the take, or less than 18 ms before its end. It also finds none when the audio does not cross its threshold.
- `prepare(..., use_imu=True)` never changes the number of rows: it raises `ValueError` if a row is marked false by `imu_valid` or has a non-finite IMU value. `load_recordings` drops such taps by default.
- Without `boards=`, it requires every board name found under `data/raw`. Move old sessions with other board names (for example the two-board `A`/`B` tests) out of `data/raw`.
- `notebooks/02_training.ipynb` does not call `merge_points` yet: with point data, it trains one class per point. Add the zone grid and the board subset there before training.

### 4.2 Plan for the month

| Phase | When | Sessions | Content | Purpose |
|---|---|---|---|---|
| **0. Feasibility** | week 1 | 1 (`..._p0`) | `--points 16x8 --taps 5`, finger only (about 25 min) | go / no-go with `01_feasibility.ipynb`, at 2 × 1 and 4 × 2 zones |
| **1. Main** | weeks 2-3 | **≥ 4** on the same table | the full §3.3 protocol | training and **held-out-session** testing |
| 2. Generalisation *(stretch)* | week 3 | 2 per extra surface, ≥ 2 surfaces | the full protocol | the multi-surface embedding and few-shot calibration |

The Phase 1 sessions vary **one thing at a time**, so the robustness study can tell what hurts:

| Session | Day | Operator | What changes |
|---|---|---|---|
| s1 | day 1 | person 1 | reference |
| s2 | day 1 | person 2 | another person tapping |
| s3 | day 2 | person 1 | another day (temperature, humidity) |
| s4 | day 2 | person 2 | objects on the table (a laptop, a cup, books; write them in `--notes`) |
| s5 | day 3 | either | boards removed and re-glued on their outlines |

That gives 1920 taps per session (1280 finger, 640 knuckle), recorded by each of the three boards. Phase 1 has about 7,700 taps or more, plus about 3.5 min of noise per session.

### 4.3 Session 3: the held-out design test (`20261216_table1_s3`, or the real date)

One lab session of about 3 hours, of which about 1 hour records. The four boards are mounted
again from zero, as a new installation would be: A (30, 70), B (140, 60), C (50, 10), D (110, 10)
(§2). Session 3 is the held-out session of the design: no model has seen its taps. It tests, in
this order:

1. the per-domain standardisation from the first taps (the calibration takes of step 2 give
   8 taps per zone, in a random order over the whole table);
2. a short calibration with labelled taps (step 2);
3. natural double taps (step 3);
4. the 10 cm dead band (the band pairs of steps 3 and 4).

All commands run from `host/`. Replace the upper-case words `CHIP_A`, `CHIP_B`, `CHIP_C`,
`CHIP_D`, `MATERIAL`, `THICKNESS`, `LEGS` and `STAMP` with the real values before you run a
command. Set once per session:

```sh
SESSION=20261216_table1_s3
ID=/dev/serial/by-id/usb-touchwood_touchwood_acquisition
PORTS="A=${ID}_CHIP_A-if00,B=${ID}_CHIP_B-if00,C=${ID}_CHIP_C-if00,D=${ID}_CHIP_D-if00"
```

The point `p00_00` is at (5, 5) cm: the point at the table corner on the side of boards C
and D, nearest to board C. Point `p<column>_<row>` is at (5 + 10 x column, 5 + 10 x row) cm.

**Time budget.** Setup and step 1: about 45 min. Steps 2 to 5 (the recording hour): about
40 to 60 min. Labelling, `NOTES.md` and backup: about 30 min. References from session 2:
a continuous pass took about 5 min, and a guided pass over 32 points with 5 taps per point
(`--points 16x8 --step 2 --offset 0,0 --taps 5`) about 11 min.

**Step 1: flash, identify, sync check, coupling check (about 20 min of the 45 min setup).**

The blocks of this section have no shell comments: zsh without `interactivecomments` reads a
`#` as an argument. Flash each board: the first `cargo run` line works when only one board is
plugged in, the second line chooses one board among several. `flash.sh --list` and the
`/dev/serial/by-id/` names show the chip identifier of each board. Then run
`identify_boards.py` and tap hard 3 times above one board; repeat for each board.

```sh
cd ../firmware
cargo run --release -p acquisition
BOARD=CHIP_A cargo run --release -p acquisition
scripts/flash.sh --list
ls -l /dev/serial/by-id/
cd ../host
uv run python scripts/identify_boards.py --seconds 6
```

- `identify_boards.py` prints the peak and the RMS of the microphone of each board: the loudest
  board is the one under the taps, that is the first arrival. Do not run it while a recording
  runs: one program can open one port. Put the sticker A, B, C or D on each board, and write
  the chip identifiers on paper. The first `record.py` run of the session (the coupling check)
  creates the session folder and writes them in `session.json` (`ports`). Copy them into
  `NOTES.md` in the session folder after the coupling check.
- Mount the four boards at A (30, 70), B (140, 60), C (50, 10), D (110, 10), with the same
  orientation (§1), fixed rigidly, cables taped (§2). Plug all four into the same USB bus:
  check in `lsusb -t` that they are under the same root hub (§2).
- **Sync check** (once per setup, §2): put two boards side by side, touching each other, plugged
  in the way you use for the session, and record 20 taps on the line between them, with an
  irregular pause of 0.7 to 1.5 s between taps:

```sh
uv run python scripts/record.py --session ${SESSION}_sync --ports "A=${ID}_CHIP_A-if00,B=${ID}_CHIP_B-if00" \
    --label sync_check --seconds 40
uv run python scripts/sync_check.py --session ${SESSION}_sync --take sync_check_STAMP
```

  The fast jitter (`usb jitter us`) must be a few microseconds, below 50 us. The difference of
  each tap between the two boards must be near zero (a few tens of microseconds) and stable,
  with a standard deviation below 30 us. Then delete `data/raw/${SESSION}_sync`: it is a check
  folder, like `_check` in §1, not a session.
- **Coupling check**, the first take of the session (it writes `session.json`): all four boards
  mounted, 10 taps at the centre of the table (80, 40), about one tap per second, irregular:

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --operator alix \
    --label coupling_check --seconds 30 --condition finger \
    --surface "table 80x160 cm, MATERIAL, THICKNESS mm" \
    --layout "A (30,70), B (140,60), C (50,10), D (110,10); table 80x160 cm; points 16x8, pitch 10 cm, first point (5,5); legs at LEGS"
uv run python scripts/sync_check.py --session $SESSION --take coupling_check_STAMP
```

  The quality line must show `taps_A=10 ... taps_D=10 paired=10` and no warning (§5).
  `sync_check.py` must accept the shared clock of the four boards (no "cannot be trusted"
  error, frame alignment within tolerance, `usb jitter us` below 50 us). Each pair of boards must
  have a stable per-tap difference: standard deviation below 30 us. The bias of the difference is
  the geometry of the centre tap (C and D arrive first, B last) and must not change from tap to
  tap. The take keeps the label `coupling_check`, which is not a tap point: the sweep drops
  such rows (`keep_tap_points`).

**Step 2: calibration taps first (about 10 min).** One guided take per zone of the 4 x 2 grid,
8 taps each, in a random order:

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --operator alix \
    --points 16x8 --step 4 --offset 1,1 --taps 8 --condition knuckle \
    --notes "calibration: 8 taps at one point of each 4x2 zone, random order"
```

- The 8 takes are labelled `p01_01`, `p05_01`, `p09_01`, `p13_01`, `p01_05`, `p05_05`, `p09_05`
  and `p13_05`, in a random order. Tap at the prompted point with the knuckle, 8 single taps,
  about one per second, irregular. Each point lies 5 cm from the centre of its zone in x and
  in y, towards `p00_00` (for example `p01_01` at (15, 15), zone centre (20, 20)): the same
  corner of each zone. The models train on knuckle taps, so the calibration uses knuckle taps.
- Do not use `--zones 8` for this. `--zones 8` records the labels `z0` to `z7` in a random
  order, and the prompt shows only the label: the operator taps at the centre of the zone
  `z<k>`, at (20 + 40 x (k % 4), 20 + 40 x (k // 4)) for the 4 x 2 grid, because zones are numbered
  row by row from the far left, like the points. But a `z` label is not a tap point
  (`p<column>_<row>`): the loader gives such a take no sample-level onset picker and no pair, and
  the sweep drops every row whose label is not a tap point (`keep_tap_points`). The labels of
  `--points 16x8 --step 4 --offset 1,1` are tap points, one inside each zone, and
  `merge_points(raw, labels, points=(16, 8), zones=(4, 2))` maps each of them to its zone.
- These 64 taps are the calibration: 8 labelled taps per zone, spread over the whole table in
  a random order.

**Step 3: natural double taps at guided random points (about 20 min).**

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --operator alix \
    --points 16x8 --taps 2 --condition knuckle \
    --notes "natural double taps: one double tap per point, 0.3 to 0.5 s between the two taps"
```

- At each prompted point, tap twice in quick succession: a natural double tap, 0.3 to 0.5 s
  between the two taps (the pairs of session 2 were 0.36 s apart, median), then wait for the
  next prompt. Exactly 2 taps per take: if the quality line shows another tap count on a board, or
  `paired` below 2, press `r` and redo the take. `record.py` warns for any count other than 2
  in this mode. A take with 3 taps forms no pair. The prompt asks for one natural double tap.
- To save time, use a subset and repeat the pass: `--points 16x8 --step 2 --offset 0,0`
  records 32 points in about 5 min; run it two or three times to get several double taps per
  point (each run re-randomises the order and records new takes).
- **Pairing.** The loader pairs only a run of exactly two consecutive rows with the same
  tap-point label within one take (`pair_runs` in `src/touchwood/dataset.py`; `tap_pair` stores
  the first row of the pair, and `sweep.Dataset.pairs` groups the two rows of a pair). Labelled
  takes (a labels CSV) always followed this rule; guided takes did not, so the guided takes of
  session 2 were never paired. Now a guided point take with exactly two detected taps forms one
  pair. Therefore: record one double tap per take, with `--taps 2`. Get several double taps
  per point from several passes over the same points, not from one take with `--taps 4`: a run
  of four rows is no pair. The take must carry a point label: use `--points`, not `--zones`.

**Step 4: one or two continuous row-major knuckle passes (about 5 min each).**

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --operator alix \
    --label sequence_pass1_2taps_rowmajor --seconds 360 --condition knuckle
```

One continuous take: all 128 points row by row from `p00_00`, each row from column 00 to
column 15, 2 taps per square, about 2 s between squares (as in session 2). Label it
afterwards:

```sh
uv run python scripts/label_sequence.py data/raw/$SESSION sequence_pass1_2taps_rowmajor \
    --boards "A=30,70 B=140,60 C=50,10 D=110,10" --columns 16 --rows 8 --taps 2
```

Optionally, one pass by the second team member: the same commands with `--operator <name>` and a
label such as `sequence_pass2_2taps_rowmajor_<name>`. The labeller needs the positions of all
four boards in `--boards`, with A first and B second.

**Step 5: a short noise take (about 1 min).**

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --operator alix \
    --label noise_silence --seconds 30 --condition none
```

Add `noise_speech` (60 s) and `noise_objects` (60 s) if time allows (§3.3).

**Step 6: backup (about 5 min).** Write `NOTES.md` in the session folder first (chip
identifiers, board mounting, anything unusual), then copy to the cluster, as for session 2.
Compare the file count on the cluster with `ls data/raw/$SESSION | wc -l` on the laptop:

```sh
rsync -a data/raw/$SESSION/ USER@arctic.criann.fr:~/touchwood/host/data/raw/$SESSION/
ssh USER@arctic.criann.fr "ls ~/touchwood/host/data/raw/$SESSION | wc -l"
```

**Known pitfalls (from §3.1, §5, §8 and the session 2 notes).**

- A soft second tap of a double tap can be lost: the detector removes a peak that comes less
  than 0.5 s after the previous one and is 18 dB weaker (the ringing filter of
  `src/touchwood/taps.py`). Tap the two taps with about the same force. The quality line then
  shows 1 tap and `record.py` warns: redo the take.
- Stopping `record.py`: the first Ctrl-C stops the current take and saves it; in guided mode it
  then shows the keep, redo or skip prompt. A second Ctrl-C exits without saving the take, and
  its `.partial` journals remain. Run
  `uv run python scripts/recover_take.py --session $SESSION` after the process has stopped.
  Recovery ignores a lock whose process no longer runs; use `--force` only when no `record.py`
  runs and the lock is still reported (a process number can be reused). Run only one
  `record.py` or `recover_take.py` per session at a time: both rewrite `takes.csv`.
- Set `--condition` correctly when the take starts. In session 2, every take was recorded as
  `finger` but tapped with a knuckle, and the condition was corrected in the notes afterwards.
- Session 2 had interrupted passes and one aborted take (a `*.partial` file left in the session
  folder). An interrupted pass still gets labels: check `--missing-row` and
  `--trim-setup-taps` of `label_sequence.py` when a whole row is absent or setup taps sit at
  the ends of the take.
- Read the quality line of every take (§5). Redo on "taps detected, N expected", dropped
  blocks, IMU samples dropped, clipping (tap softer), "only N taps heard by all boards", no audio
  (firmware or cable), no IMU data (reflash `acquisition`).
- Tap on the centre of the square, within about 1 cm: the point label is the position. One tap
  type per take. About one tap per second, irregular. No double taps, except in step 3. Hands
  off the table between taps. Keep quiet during a take.
- All boards on the same USB bus (`lsusb -t`). A take without sync frames on every board falls
  back to the host arrival time (about 0.1 ms), which is too coarse for the time differences.
- Use the `by-id` names in `--ports`, never `/dev/ttyACM*`. The `noise_` prefix keeps the noise
  takes out of the training data. `data/raw/` is git-ignored: never `git add` a recording, and
  never write into another session's folder (a session folder is append-only, §6).

---

## 5. Quality checks

**After each take**, read the quality line:

| Message | Meaning | Action |
|---|---|---|
| `imu_A=… imu_dropped_A=0, taps_A=10 … paired=10` | all good | `k` |
| `taps detected, 10 expected` | double taps, too soft, or a noise counted as a tap | `r` |
| `dropped blocks` | USB could not keep up | close other apps, move the board from the hub to a port of the computer, `r` |
| `IMU samples dropped` / `IMU FIFO overrun` | USB or firmware could not keep up with the IMU | same as dropped blocks, `r` |
| `no IMU data received` | the info frame announces an IMU but none arrived | reflash `acquisition`, reopen the port |
| `clipping` | the tap is too strong for the microphone | tap softer, `r` |
| `only N taps heard by all boards` | one board barely hears the taps | check how it is fixed, and its cable |
| `no audio received` | wrong port, firmware not flashed, or a charge-only cable | fix it before going on |

**After each session**:

1. Open `data/raw/<session>/takes.csv`: one line per kept take, with the expected labels and conditions.
2. Run `notebooks/01_feasibility.ipynb`: check the tap counts per point and the plots, and look for an outlier take.
3. Write anything unusual in a `NOTES.md` inside the session folder (someone bumped the table, a heater was on, ...).

**Removing a bad take afterwards**: delete *all* files with its stamp (one file per board, for example `A_p03_02_142233.npz`, `B_p03_02_142233.npz` and `C_p03_02_142233.npz`) and its line in `takes.csv`. Never rename files: the loader parses `<board>_<label>_<stamp>.npz`.

---

## 6. Storage and backup

- `data/raw/` is **git-ignored**: new recordings do not go into the repository. Session 1 (`20261201_table1_s1`, 20 MB) is the exception: it is in the repository as a sample.
- After each session, copy the session folder to a shared drive (a Nextcloud folder, for example). Each teammate can then point `host/data/raw` to it, or synchronise it. Recordings are small: about 2 MB per minute and per board.
- A session folder is **append-only**. Do not edit an old session. Record a new one instead.

---

## 7. Known limitations

- **Time difference between boards is as precise as the SOF synchronisation allows (see §2), not more.** Each tap window starts 5 ms before the onset of *its own board*, so the windows do not carry the time difference. In labelled and guided takes, this onset is the sample-level pick. On session 2, the pick is about 0.45 ms later on average than the 2 ms frame onset of the guided detector. A board at run time that triggers on frames does not place the window at the same sample. The time difference is available as `t_<board>` in `load_recordings` (resolution: see §2), and refined by `scripts/sync_check.py`. Takes recorded before the sync frame existed have no shared time. Session 2 used the synchronisation on real boards, but the check of §2 with two boards side by side has no recorded result.
- **IMU on Rev1 boards only** (see §1). The audio/IMU alignment through the board timestamps is not verified with a sharp event yet.
- `load_recordings` keeps a tap only if every loaded board heard it. A tap that one loaded board missed is dropped from that load.
- Onset detection uses an energy threshold (`touchwood/taps.py`). Very soft taps may be missed. That is acceptable: the board will not see them either.

## 8. Troubleshooting

- **`Permission denied: /dev/ttyACM0`**: add yourself to the `dialout` group (`sudo usermod -aG dialout $USER`), then log out and back in.
- **A board is missing from `/dev/serial/by-id/`, or two boards have the same name**: the board runs a firmware older than the chip identifier serial number. Reflash `acquisition`.
- **No info frame**: the firmware sends it when the port opens. Unplug and replug, or reflash.
- **The board does not reboot into the bootloader when flashing**: double-tap reset (the light-emitting diode (LED) pulses), then flash again.
