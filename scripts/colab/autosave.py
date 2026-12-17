"""Copy run outputs and derived data to Google Drive every five minutes. Runs as its own process on Colab."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive/ModiVision")
PAIRS = [(Path("/content/runs"), DRIVE / "runs"), (Path("/content/modivision/data/processed"), DRIVE / "processed")]


def copy_changed(source: Path, target: Path) -> int:
    count = 0
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix in (".tmp", ".pid"):
            continue
        goal = target / path.relative_to(source)
        info = path.stat()
        if goal.exists() and goal.stat().st_size == info.st_size and goal.stat().st_mtime >= info.st_mtime:
            continue
        goal.parent.mkdir(parents=True, exist_ok=True)
        part = goal.with_name(goal.name + ".part")
        shutil.copyfile(path, part)
        os.replace(part, goal)
        count += 1
    return count


def main() -> None:
    while True:
        try:
            if not os.path.ismount("/content/drive"):
                raise OSError("Google Drive is not mounted")
            copied = sum(copy_changed(a, b) for a, b in PAIRS if a.is_dir())
            print(time.strftime("%H:%M:%S"), "copied", copied, flush=True)
        except Exception as error:  # a failed copy must not end the autosave
            print(time.strftime("%H:%M:%S"), "ERROR", repr(error), flush=True)
        time.sleep(300)


if __name__ == "__main__":
    main()
