"""Score and search the positions of N boards (4 by default) under an 80 x 160 cm table (host/DATASET.md §2).

Geometric model only: no vibration modes, legs or attenuation. It ranks layouts; it does not
predict accuracy.

- Tap points: 16 x 8, x = 5 + 10 c, y = 5 + 10 r (cm, from the far left corner).
- One board: distance alone gives circles, so the board relies on its fingerprint. The table
  is symmetric about x = 80 and y = 40: a board on a centre line receives the same signal from
  mirror-image taps. Score: distance to the nearest centre line, capped at 20 cm.
- Several boards: timing and energy give the distance from each board to the tap. Resolution
  of a subset: 10th percentile of the separation of neighbouring points (10 cm apart) in
  distance space, capped at 10 cm. Two boards (or three on one line) cannot tell apart the
  mirror images across their line: the score is multiplied by the share of the table without
  such an ambiguity.
- J = mean single-board score / 20 cm + mean subset score for each subset size from 2 to N
  boards (maximum N).
Constraints: boards on crossings of the 10 cm grid lines, 30 cm apart or more.

    uv run python scripts/board_layout.py [--boards N] [--restarts R]
"""

import argparse
import itertools

import numpy as np

W, D = 160.0, 80.0
NC, NR = 16, 8  # 10 cm squares over the whole table
X0, Y0, X1, Y1 = 0, 0, 160, 80  # tap area
PX = 5 + 10 * np.arange(NC)
PY = 5 + 10 * np.arange(NR)
P = np.array([(x, y) for y in PY for x in PX])
idx = {(c, r): r * NC + c for r in range(NR) for c in range(NC)}
NEIGH = [
    (idx[c, r], idx[c + dc, r + dr])
    for r in range(NR)
    for c in range(NC)
    for dc, dr in ((1, 0), (0, 1))
    if c + dc < NC and r + dr < NR
]
NEIGH = np.array(NEIGH)


def spread(B):
    B = np.asarray(B)
    return min(np.hypot(*(B[i] - B[j])) for i, j in itertools.combinations(range(len(B)), 2)) >= 30


def allowed(b):
    x, y = b
    if not (5 <= x <= W - 5 and 5 <= y <= D - 5):
        return False
    return np.min(np.hypot(P[:, 0] - x, P[:, 1] - y)) >= 4


def subset_score(boards):
    d = np.hypot(P[:, None, 0] - boards[None, :, 0], P[:, None, 1] - boards[None, :, 1])
    f = d  # with timing and energy, each board measures its distance to the tap
    sep_n = np.linalg.norm(f[NEIGH[:, 0]] - f[NEIGH[:, 1]], axis=1)
    if len(boards) == 2:
        amb = mirror_ambiguity(boards[0], boards[1])
    elif len(boards) == 3 and collinear_pair(boards) is not None:
        amb = mirror_ambiguity(*collinear_pair(boards))
    else:
        amb = 0.0
    return np.percentile(sep_n, 10), amb


def single_score(b):
    return min(abs(b[0] - W / 2), abs(b[1] - D / 2), 20.0)


FINE = np.array([(x, y) for y in np.arange(Y0 + 0.5, Y1, 1.0) for x in np.arange(X0 + 0.5, X1, 1.0)])


def mirror_ambiguity(a, b):
    """Share of the tap area whose mirror image across the line through boards a and b also
    falls in the tap area, more than 5 cm away. Two distances cannot tell these taps apart."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = (b - a) / np.linalg.norm(b - a)
    v = FINE - a
    m = a + np.outer(v @ u, u) * 2 - v  # reflection across the line
    inside = (m[:, 0] >= X0) & (m[:, 0] <= X1) & (m[:, 1] >= Y0) & (m[:, 1] <= Y1)
    far = np.hypot(*(m - FINE).T) > 5
    return float(np.mean(inside & far))


def collinear_pair(B):
    """For 3 boards (only) less than 5 cm from one line, two of them, which define that line (else None)."""
    for i, j in itertools.combinations(range(len(B)), 2):
        k = 3 - i - j
        u = (B[j] - B[i]) / np.linalg.norm(B[j] - B[i])
        w = B[k] - B[i]
        if abs(u[0] * w[1] - u[1] * w[0]) < 5:
            return B[i], B[j]
    return None


def quality(res):
    """0..1: resolution (10th percentile of neighbour separation, 10 cm = 1) times freedom from
    mirror ambiguity (share of the tap area)."""
    return min(res[0], 10) / 10 * (1 - res[1])


def layout_score(B, detail=False):
    B = np.asarray(B, dtype=float)
    n = len(B)
    singles = [single_score(b) for b in B]
    rows = {}
    for k in range(2, n + 1):
        res = [subset_score(B[list(s)]) for s in itertools.combinations(range(n), k)]
        q = [quality(r) for r in res]
        rows[k] = (
            np.mean([r[0] for r in res]),
            np.min([r[0] for r in res]),
            np.min([r[1] for r in res]),
            np.mean(q),
            float(np.mean([r[1] for r in res])),
            len(res),
        )
    # Each configuration size counts the same: 1 board, 2 boards, ..., N boards.
    j = np.mean(singles) / 20 + sum(rows[k][3] for k in range(2, n + 1))
    if detail:
        return j, singles, rows
    return j


def snap(B):
    return np.clip(np.round(np.asarray(B) / 10) * 10, [10, 10], [W - 10, D - 10])


def search(family, seed, n, iters=3000):
    rng = np.random.default_rng(seed)

    def sample():
        while True:
            if family == "centre+edges":
                c = rng.uniform([55, 25], [105, 55])
                e = []
                for side in rng.choice(4, n - 1, replace=False):
                    t = rng.uniform(15, 145) if side < 2 else rng.uniform(12, 68)
                    off = rng.uniform(5, 12)
                    e.append([(t, off), (t, D - off), (off, t), (W - off, t)][side])
                B = np.array([c, *e])
            else:
                B = rng.uniform([5, 5], [W - 5, D - 5], size=(n, 2))
            B = snap(B)
            if all(allowed(b) for b in B) and spread(B):
                return B

    best = sample()
    best_j = layout_score(best)
    step = 10.0
    for i in range(iters):
        cand = best.copy()
        k = rng.integers(n)
        cand[k] += rng.normal(0, step, 2)
        cand = snap(cand)
        if family == "centre+edges" and k > 0:
            # keep edge boards within 10 cm of an edge
            x, y = cand[k]
            if min(x, W - x, y, D - y) > 10:
                continue
        if family == "centre+edges" and k == 0:
            x, y = cand[0]
            if not (40 <= x <= 120 and 20 <= y <= 60):
                continue
        if not all(allowed(b) for b in cand) or not spread(cand):
            continue
        j = layout_score(cand)
        if j > best_j:
            best, best_j = cand, j
        if i % 1000 == 999:
            step = max(2.0, step / 2)
    return best_j, best


def report(name, B):
    j, singles, rows = layout_score(B, detail=True)
    pos = ", ".join(f"({x:.0f},{y:.0f})" for x, y in np.asarray(B))
    print(f"{name:22} J={j:5.2f}  boards {pos}")
    print(f"{'':22} single: distance to centre lines {', '.join(f'{s:.0f}' for s in singles)} cm")
    for k in sorted(rows):
        m, w, _, q, amb, _ = rows[k]
        print(
            f"{'':22} {k} boards: quality {q:4.2f}, resolution mean {m:4.1f} cm (worst subset {w:4.1f}), "
            f"mirror-ambiguous area {amb:4.0%} on average"
        )


LAYOUT_4 = {"A": (30, 10), "B": (130, 10), "C": (110, 70), "D": (50, 70)}  # host/DATASET.md

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Score and search the positions of N boards under the table.")
    ap.add_argument("--boards", type=int, default=4, help="number of boards, 2 to 4 (default 4)")
    ap.add_argument("--restarts", type=int, default=8, help="random restarts per family (default 8)")
    args = ap.parse_args()
    n = args.boards
    if not 2 <= n <= 4:
        ap.error("--boards must be 2, 3 or 4 (the centre+edges family uses one table side per edge board)")
    if args.restarts < 1:
        ap.error("--restarts must be 1 or more")
    if n == 4:
        report("corners", [(10, 10), (150, 10), (150, 70), (10, 70)])
        report("centre + 3 midpoints", [(80, 40), (10, 40), (150, 40), (80, 10)])
        report("all on the far edge", [(10, 10), (60, 10), (100, 10), (150, 10)])
        report("A, B, C, D (DATASET.md)", list(LAYOUT_4.values()))
    else:
        # The best subset of the four-board layout: the layout to use if a board is missing.
        subsets = [(layout_score([LAYOUT_4[x] for x in names]), names) for names in itertools.combinations(LAYOUT_4, n)]
        names = max(subsets)[1]
        report(f"best {n} of A-D: {''.join(names)}", [LAYOUT_4[x] for x in names])
    for family in ("centre+edges", "free"):
        results = sorted((search(family, s, n) for s in range(args.restarts)), key=lambda r: -r[0])
        report(f"best {family}", results[0][1])
