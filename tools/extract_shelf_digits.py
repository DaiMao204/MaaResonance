"""Extract anonymous 13x9 stock glyphs from manually annotated 720p BGR captures."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# 2026-12-23 PC and MuMu trade replays. Labels checked against the original
# merchandise cards. Each y is the first white footer row, not a text box.
ROWS = {
    "adb-0319": ((244, "13"), (364, "25"), (483, "66"), (603, "80")),
    "adb-0329": ((286, "98"), (405, "119"), (525, "138"), (644, "173")),
    "adb-0768": ((244, "67"), (364, "94"), (483, "120"), (602, "140")),
    "pc-0204": ((244, "54"), (364, "76"), (483, "101"), (602, "126")),
    "pc-0396": ((244, "31"), (364, "29"), (483, "54"), (602, "92")),
}


def _strips(source: Path):
    """Yield the same 28x55 BGR crop from private frames or the public fixture."""
    if source.is_file():
        with np.load(source, allow_pickle=False) as archive:
            frames, bottoms, numbers, strips = (archive[key] for key in ("frames", "bottoms", "numbers", "strips"))
        if strips.shape != (len(frames), 28, 55, 3) or strips.dtype != np.uint8:
            raise ValueError("Invalid stock strips")
        lookup = {(key, int(y)): (str(n), strip)
                  for key, y, n, strip in zip(frames, bottoms, numbers, strips, strict=True)}
        if len(lookup) != len(frames):
            raise ValueError("Duplicate stock strips")
        for key, rows in ROWS.items():
            for bottom, value in rows:
                if (key, bottom) not in lookup or lookup[key, bottom][0] != value:
                    raise ValueError(f"Missing or mislabeled strip at {key} {bottom}")
                yield key, bottom, value, lookup[key, bottom][1]
        return
    for key, rows in ROWS.items():
        frame = np.load(source / f"{key}-shelf.npy", allow_pickle=False)
        if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
            raise ValueError(f"Unexpected frame for {key}")
        for bottom, value in rows:
            yield key, bottom, value, frame[bottom-22:bottom+6, 560:615]


def extract(source: Path, target: Path) -> None:
    examples, labels = [], []
    for key, bottom, value, strip in _strips(source):
        gray = strip.min(axis=2)
        if ((gray[22:24, :53] >= 220).sum(axis=1) < 50).any():
            raise ValueError(f"Missing footer at {key} {bottom}")
        for index, char in enumerate(reversed(value)):
            right = 50 - 9 * index
            examples.append(gray[9:22, right-9:right])
            labels.append(int(char))
    if set(labels) != set(range(10)):
        raise ValueError("Incomplete alphabet")
    np.savez_compressed(target, glyphs=np.stack(examples), labels=np.array(labels, np.uint8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="shelf_fields.npz or directory of original *-shelf.npy frames")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.frames, args.output)
