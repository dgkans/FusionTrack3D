"""Selectively extract nuScenes v1.0-mini: metadata tables + CAM_FRONT and LIDAR_TOP keyframes only.

The full mini archive (~4 GB) also holds 5 other cameras, radars, LiDAR sweeps and maps that this
project does not use. Streaming extraction keeps only what is needed (~0.5 GB).

Download v1.0-mini.tgz yourself from https://www.nuscenes.org/nuscenes#download (free account,
non-commercial terms), then:
    python scripts/prepare_data.py --tgz data/v1.0-mini.tgz --out data/nuscenes
"""

from __future__ import annotations

import argparse
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath

KEEP = re.compile(r"(?:^|/)(v1\.0-mini/[^/]+\.json|samples/CAM_FRONT/[^/]+\.jpg|samples/LIDAR_TOP/[^/]+\.pcd\.bin|LICENSE)$")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tgz", default="data/v1.0-mini.tgz")
    ap.add_argument("--out", default="data/nuscenes")
    args = ap.parse_args()
    tgz, out = Path(args.tgz), Path(args.out)
    if not tgz.is_file():
        raise SystemExit(f"{tgz} not found. Download v1.0-mini.tgz from https://www.nuscenes.org/nuscenes#download "
                         "(requires your own account and acceptance of the nuScenes terms of use).")
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 2**30
    print(f"archive {tgz.stat().st_size / 2**30:.2f} GB, free disk {free:.1f} GB")
    if free < 1.0:
        raise SystemExit("Less than 1 GB free; aborting")
    kept = skipped = 0
    kept_bytes = 0
    with tarfile.open(tgz, "r|gz") as tar:  # streaming mode: one pass, no random access needed
        for member in tar:
            m = KEEP.search(member.name)
            if not member.isfile() or m is None:
                skipped += 1
                continue
            rel = PurePosixPath(m.group(1))
            if rel.is_absolute() or ".." in rel.parts:  # never write outside --out
                raise SystemExit(f"unsafe path in archive: {member.name}")
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            with open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
            kept += 1
            kept_bytes += member.size
            if kept % 200 == 0:
                print(f"  extracted {kept} files ({kept_bytes / 2**20:.0f} MB)")
    print(f"done: kept {kept} files ({kept_bytes / 2**20:.0f} MB) in {out}, skipped {skipped} entries")
    n_cam = len(list((out / "samples/CAM_FRONT").glob("*.jpg")))
    n_lid = len(list((out / "samples/LIDAR_TOP").glob("*.pcd.bin")))
    print(f"CAM_FRONT keyframes: {n_cam}, LIDAR_TOP keyframes: {n_lid}")
    print(f"You may now delete {tgz} to reclaim {tgz.stat().st_size / 2**30:.1f} GB (it is not needed for any command).")


if __name__ == "__main__":
    main()
