"""Recover takes left in a session after a process crash."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from types import SimpleNamespace

import record

from touchwood.protocol import Decoder
from touchwood.recording import Take, consume_frame, lock_is_live, read_journal, read_journal_header


def recover_journal(path: Path) -> tuple[Take, str]:
    """Decode one journal with the same frame decoder as record.py."""
    decoder = Decoder(wait_for_info=False)
    metadata = read_journal_header(path)
    take = Take(t0=metadata["t0"])
    info = metadata["info"]
    for host_time, data in read_journal(path):
        for frame in decoder.feed(data):
            value = consume_frame(take, frame, host_time)
            if value is not None:
                info = value
    return take.finish(), info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="session name under host/data/raw")
    parser.add_argument("--data", type=Path, default=record.DATA, help="raw data directory")
    parser.add_argument("--force", action="store_true", help="replace existing take files")
    args = parser.parse_args()
    session_dir = args.data / args.session
    journals = sorted(session_dir.glob("*.partial"))
    if not journals:
        parser.error(f"no journal files in {session_dir}")
    locks = [path for path in journals if path.with_name(path.name + ".lock").exists()]
    live_locks = [path for path in locks if lock_is_live(path.with_name(path.name + ".lock"))]
    if live_locks and not args.force:
        parser.error(
            f"journal is still live: {live_locks[0]} (its lock names a running process). Stop record.py first. "
            "If no record.py runs, the process number was reused: run again with --force."
        )
    groups: dict[tuple[str, str], dict[str, Path]] = {}
    for path in journals:
        match = re.fullmatch(r"([^_]+)_(.+)_([0-9]{6})\.partial", path.name)
        if not match:
            print(f"skip unrecognised journal name {path.name}")
            continue
        board, label, stamp = match.groups()
        groups.setdefault((label, stamp), {})[board] = path
    recovered = 0
    for (label, stamp), paths in groups.items():
        takes = {}
        readers = {}
        try:
            for board, path in paths.items():
                take, info = recover_journal(path)
                takes[board] = take
                readers[board] = SimpleNamespace(info=info)
        except Exception as exc:  # noqa: BLE001 - malformed journals must not block other groups.
            print(f"damaged journal for {label}_{stamp}: {exc}")
            continue
        stats, warnings = record.check_take(takes, readers, None)
        notes = "recovered"
        if warnings:
            notes += "; " + "; ".join(warnings)
        save_args = SimpleNamespace(condition="", operator="", notes=notes)
        try:
            record.save_take(
                session_dir,
                label,
                takes,
                readers,
                stats,
                save_args,
                stamp=stamp,
                notes=notes,
                journals=paths,
                force=args.force,
            )
        except FileExistsError as exc:
            print(f"already recovered {label}_{stamp}: {exc}")
            continue
        except ValueError as exc:  # for example a damaged takes.csv: nothing was written for this take
            print(f"cannot recover {label}_{stamp}: {exc}")
            continue
        print(f"recovered {label}_{stamp} ({', '.join(sorted(paths))})")
        recovered += 1
    if not recovered:
        parser.error("no recognisable journal files")


if __name__ == "__main__":
    main()
