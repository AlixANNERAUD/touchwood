# Dataset recording procedure

How to record the touchwood dataset, step by step. Follow it to the letter: most dataset problems come from small inconsistencies between sessions that nobody wrote down.

**Vocabulary**

- **Session**: one physical setup (a surface, the board positions, a day). Its folder is `data/raw/<session>/`. The test set is a *held-out session*, so a session must be internally consistent. A session is never mixed with another one.
- **Point**: one marked tap position on the surface, `p<column>_<row>`, from `p00_00` to `p11_05`.
- **Take**: one continuous recording of one point (or of noise) by all boards at once.
- **Zone**: a group of points that the model treats as one class. Zones are chosen *after* the recording (§4).
- **Operator**: the person who taps. It is the value of `--operator`.

```mermaid
flowchart LR
    P["Prepare once<br/>(§1)"] --> S["Set up the table<br/>(§2)"] --> R["Record a session<br/>(§3)"] --> Q["Check quality<br/>(§5)"] --> B["Back up<br/>(§6)"]
    Q -- "bad take" --> R
```

**Design in one paragraph.** We record the dataset once and choose the precision and the board configuration afterwards. Each tap is labelled with its point, on a grid with a 10 cm pitch, so the points can be merged into zones of 10, 20, 30 or 60 cm (§4). Four boards record every tap at the same time, so any subset of 1, 2 or 3 boards can be tested without a new recording.

---

## 1. Before the first session (once)

**Equipment**

- 4× Arduino Nano 33 BLE **Sense**, all of the **same revision** (§1, "Identify the boards"). Name them **C** (centre), **L** (left end), **R** (right end) and **F** (far edge).
- 4 USB data cables (not charge-only), long enough to reach the middle of the table from the computer. If the computer has fewer than 4 free ports, use a powered USB hub and check for dropped blocks (§5).
- Laptop with this repository (`host/` environment synced, `firmware/` builds).
- Masking tape (about 25 m) and a marker, a tape measure, a set square, thin double-sided tape or Blu-Tack, and gaffer tape for the cables.

**Flash and identify the boards.** Plug in one board at a time:

```sh
cd firmware
cargo run --release -p acquisition      # the board is the only one plugged in, on /dev/ttyACM0
ls -l /dev/serial/by-id/                # its name ends with its chip identifier
```

- The firmware gives each board a USB name with its chip identifier, for example `/dev/serial/by-id/usb-touchwood_touchwood_acquisition_969305309bfdddb5-if00`. This name does not change with the order of plugging.
- Put a sticker **C**, **L**, **R** or **F** on the board and write its `by-id` name in a table in the session notes. Use these names in `--ports`, never `/dev/ttyACM*` (§3.1).
- Open the port once (for example with `uv run python scripts/record.py --session _check --label noise_check --seconds 3`). The info frame shows `id=` and the IMU, which gives the **board revision** (`LSM9DS1` = Rev1, `BMI270` = Rev2). Write the revision in §2 of the README at the repository root, then delete `data/raw/_check`.

> ⚠️ The firmware streams the IMU on Rev1 boards only (LSM9DS1). A Rev2 board (BMI270) records audio only: its info frame says `imu_fs=0`. Use four boards of the same revision, or the comparison of board subsets mixes two sensors.

**Choose the board orientation** (once, with one board). Record 10 taps at a few points with the components towards the wood, then 10 with the components away from it (`--label orientation_down` and `--label orientation_up`). Keep the orientation with the larger and cleaner taps, and use it for all boards in every session.

---

## 2. Setting up the table

The positions below are for a table of 80 × 160 cm: 160 cm wide and 80 cm deep, as seen by the operator. Coordinates are in cm from the **far left corner**, as seen by the operator who sits at the long side: x goes to the right, y goes towards the operator. The drawing is not to scale.

```
x: 0    20                     80        110      140    160
   +---------------------------------------F-------------+  y = 0
   |    +--------------------------------------------+   |  y = 10
   |    |  p00_00  p01_00   ...                 p11_00|  R |  y = 28 (R)
   |    |                           · (80,40)        |   |
   | L  |                    C                       |   |  y = 50 (C), 52 (L)
   |    |  p00_05  p01_05   ...                 p11_05|   |
   |    +--------------------------------------------+   |  y = 70
   +-----------------------------------------------------+  y = 80
                         (operator side)
```

**Tap points.** The tap area is the central 120 × 60 cm (x from 20 to 140, y from 10 to 70). Divide it into 10 cm squares: 12 columns and 6 rows. The point `p<column>_<row>` is the centre of a square, at x = 25 + 10 × column and y = 15 + 10 × row.

1. Stick masking tape along the 13 lines x = 20, 30, ..., 140 and the 7 lines y = 10, 20, ..., 70. Use the set square to keep them square to the table edge.
2. Write the column numbers (`00` to `11`) along the far line and the row numbers (`00` to `05`) along the left line.
3. Do not tape over the centre of a square: the operator taps there.

**Boards.** Fix the four boards *under* the table, centred on these positions:

| Board | Position (x, y) | Where |
|---|---|---|
| C | (70, 50) | under the tap area, 10 cm left of and 10 cm in front of the centre, between four points |
| L | (8, 52) | left end, 12 cm in front of the centre line |
| R | (152, 28) | right end, 12 cm behind the centre line |
| F | (110, 8) | far edge, 30 cm right of the middle |

**Why these positions.** A rectangular table is symmetric about its two centre lines (x = 80 and y = 40). A board on a centre line receives the same signal from two taps that are mirror images of each other across that line, and a board at the exact centre receives the same signal from four such taps. The positions above are 10 to 30 cm away from both centre lines, so no single board has this ambiguity. The layout still covers the configurations a user could choose: a board in the middle, at an end, or on a long edge.

- **Legs and frame.** Keep each board 10 to 15 cm away from a leg or a crossbar: they damp the vibrations. If a position is too close, move the board, and write the new position down.
- Fix the boards **rigidly**: thin double-sided tape or Blu-Tack, pressed hard. Thick foam tape damps the vibrations.
- Use the **same orientation** for all boards (§1).
- **Draw the outline** of each board with a marker, so it can be put back in the same place.
- **Tape the USB cables** along the underside of the table to a leg. A cable swinging or rubbing makes noise and shakes the board. Board C needs the longest cable.

**Measure and write down** (it goes into `--layout`): table size, material and thickness, the position of each board, the grid origin and pitch, and the position of the legs.

**Synchronisation wire (decide before the first session).** The time difference of arrival (TDOA) between boards needs clocks aligned to tens of µs, which USB cannot give (README §3.1). A wire that carries one pulse from one board to the other three gives this alignment. The firmware does not support it yet. If you want TDOA in the study, the sync input must be added to `acquisition` and the wire installed **before** the first session: it cannot be added to recordings afterwards.

---

## 3. Recording a session

### 3.1 Start

```sh
cd host
ls -l /dev/serial/by-id/                                 # the four boards must be listed
SESSION=20261210_table1_s1                               # <date>_<surface>_<setup>
ID=/dev/serial/by-id/usb-touchwood_touchwood_acquisition
PORTS=C=${ID}_<id of C>-if00,L=${ID}_<id of L>-if00,R=${ID}_<id of R>-if00,F=${ID}_<id of F>-if00
```

- Use a new `SESSION` name whenever the setup changes: another day, boards re-glued, another surface.
- The **first** command of a session also records its metadata:

```sh
uv run python scripts/record.py --session $SESSION --ports $PORTS --points 12x6 --taps 10 \
    --condition finger --operator alix \
    --surface "table 80x160 cm, <material>, <thickness> mm" \
    --layout "C (70,50), L (8,52), R (152,28), F (110,8); points 12x6, pitch 10 cm, first point (25,15); legs at ..."
```

The script shuffles the order of the 72 points. For each point, it waits for **Enter**, records until it has heard 10 taps (or 45 s at most), prints a quality line, and asks **[k]eep / [r]edo / [s]kip**.

### 3.2 How to tap

- **Tap on the centre of the square**, within about 1 cm. The point label is the position: a tap elsewhere is a wrong label.
- **About one tap per second, with irregular intervals.** Irregular intervals let the recordings of the boards be aligned automatically.
- Within a take, use **one tap type only**, the one given by `--condition` (`finger` = fingertip, `knuckle` = knuckle). Use a natural, medium force, and vary it a little.
- **No double taps.** If one happens, finish the take and redo it (`r`).
- **Hands off the table between taps**, including the other hand. Do not lean on the table, and keep the table empty unless the condition says otherwise.
- Keep quiet during a take: no talking, no typing on the laptop if it sits on the same table. Put it on another table if possible.

### 3.3 Takes of a session (about 50 min)

| # | Command (after the common options) | Takes |
|---|---|---|
| 1 | `--points 12x6 --taps 10 --condition finger` | 72 points × 10 taps |
| 2 | `--points 12x6 --taps 5 --condition knuckle` | 72 points × 5 taps |
| 3 | `--label noise_silence --seconds 30` | nobody touches anything |
| 4 | `--label noise_speech --seconds 60` | people talking around the table |
| 5 | `--label noise_objects --seconds 60` | putting down and picking up a cup, a phone, a pen; sliding a sheet of paper |
| 6 | `--label noise_typing --seconds 60` | typing on a keyboard set *on* the table |

The `noise_*` takes are not points. They measure **false triggers** of the tap detector, and later they train a "not a tap" class.

---

## 4. Dataset plan and use

### 4.1 Zones and board subsets

One recording gives several precisions and several board sets.

**Zones.** `touchwood.dataset.merge_points` relabels the points into zones of a coarser grid. Zones are numbered row by row from the far left, like the points. Each zone contains the taps of all its points, so the model learns the whole zone, not one spot.

| Zones | Zone size | Points per zone | Use |
|---|---|---|---|
| 2 × 1 | 60 cm | 36 | sanity check (left or right half) |
| 4 × 2 | 30 cm | 9 | main model, 8 zones |
| 6 × 3 | 20 cm | 4 | 18 zones |
| 12 × 6 | 10 cm | 1 | the finest resolution; also (x, y) regression |

```python
raw, labels = load_recordings(Path("data/raw"))          # labels p00_00 ... p11_05
raw, zones = merge_points(raw, labels, points=(12, 6), zones=(4, 2))
inputs = prepare(raw, boards=("L", "R"), use_imu=True)   # any subset of C, L, R, F
```

**Board subsets.** `load_recordings` keeps a tap only if all four boards heard it, so every subset uses the same taps. Choose the subset with `boards` in `prepare`. Configurations worth comparing:

| Boards | Configurations |
|---|---|
| 1 | C (middle), L or R (end), F (long edge) |
| 2 | L + R (opposite ends), C + one edge board, F + one end board |
| 3 | the four triplets |
| 4 | all boards (upper bound) |

### 4.2 Plan for the month

| Phase | When | Sessions | Content | Purpose |
|---|---|---|---|---|
| **0. Feasibility** | week 1 | 1 (`..._p0`) | `--points 12x6 --taps 5`, finger only (about 15 min) | go / no-go with `01_feasibility.ipynb`, at 2 × 1 and 4 × 2 zones |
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

That gives 1080 taps per session (720 finger, 360 knuckle), recorded by each of the four boards, so about 4,000 or more for Phase 1, plus about 4 min of noise per session.

---

## 5. Quality checks

**After each take**, read the quality line:

| Message | Meaning | Action |
|---|---|---|
| `imu_C=… imu_dropped_C=0, taps_C=10 … paired=10` | all good | `k` |
| `taps detected, 10 expected` | double taps, too soft, or a noise counted as a tap | `r` |
| `dropped blocks` | USB could not keep up | close other apps, use another USB port (not a hub), `r` |
| `IMU samples dropped` / `IMU FIFO overrun` | USB or firmware could not keep up with the IMU | same as dropped blocks, `r` |
| `no IMU data received` | the info frame announces an IMU but none arrived | reflash `acquisition`, reopen the port |
| `clipping` | the tap is too strong for the microphone | tap softer, `r` |
| `only N taps heard by all boards` | one board barely hears the taps | check how it is fixed, and its cable |
| `no audio received` | wrong port, firmware not flashed, or a charge-only cable | fix it before going on |

**After each session**:

1. Open `data/raw/<session>/takes.csv`: one line per kept take, with the expected labels and conditions.
2. Run `notebooks/01_feasibility.ipynb`: check the tap counts per point and the plots, and look for an outlier take.
3. Write anything unusual in a `NOTES.md` inside the session folder (someone bumped the table, a heater was on, ...).

**Removing a bad take afterwards**: delete *all* files with its stamp (`C_p03_02_142233.npz`, `L_p03_02_142233.npz`, `R_...` and `F_...`) and its line in `takes.csv`. Never rename files: the loader parses `<board>_<label>_<stamp>.npz`.

---

## 6. Storage and backup

- `data/raw/` is **git-ignored**: recordings never go into the repository.
- After each session, copy the session folder to a shared drive (a Nextcloud folder, for example). Each teammate can then point `host/data/raw` to it, or synchronise it. Recordings are small: about 2 MB per minute and per board.
- A session folder is **append-only**. Don't edit an old session; record a new one instead.

---

## 7. Known limitations

- **No microsecond synchronisation between boards.** Each board's tap window starts at the onset *that board* detected, exactly as each board will do on its own at run time. The energy ratio between boards is kept, but the time difference of arrival (TDOA) is not. For TDOA, the general-purpose input/output (GPIO) synchronisation wire and its firmware support must exist before the first session (§2).
- **IMU on Rev1 boards only** (see §1). The audio/IMU alignment through the board timestamps is not verified with a sharp event yet.
- `load_recordings` keeps a tap only if every board heard it. A tap that one board missed is lost for all board subsets.
- Onset detection uses an energy threshold (`touchwood/taps.py`). Very soft taps may be missed. That is acceptable: the board will not see them either.

## 8. Troubleshooting

- **`Permission denied: /dev/ttyACM0`**: add yourself to the `dialout` group (`sudo usermod -aG dialout $USER`), then log out and back in.
- **A board is missing from `/dev/serial/by-id/`, or two boards have the same name**: the board runs a firmware older than the chip identifier serial number. Reflash `acquisition`.
- **No info frame**: the firmware sends it when the port opens. Unplug and replug, or reflash.
- **The board does not reboot into the bootloader when flashing**: double-tap reset (the light-emitting diode (LED) pulses), then flash again.
