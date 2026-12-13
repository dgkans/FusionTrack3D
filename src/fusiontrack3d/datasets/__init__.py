from __future__ import annotations

from .base import Dataset
from .synthetic import SyntheticDataset


def build_dataset(cfg: dict) -> Dataset:
    d = cfg["dataset"]
    if d["name"] == "synthetic":
        return SyntheticDataset(num_frames=d["synthetic"]["num_frames"], dt=d["synthetic"]["dt"], seed=cfg["seed"])
    from .nuscenes import NuScenesDataset

    return NuScenesDataset(d["root"], version=d["version"], max_sensor_offset_s=d["max_sensor_offset_s"])


def selected_sequences(ds: Dataset, cfg: dict) -> list[str]:
    seqs = cfg["dataset"]["sequences"] or ds.sequences(cfg["dataset"]["split"])
    unknown = [s for s in seqs if s not in ds.sequences("all")]
    if unknown:
        raise ValueError(f"Unknown sequences {unknown}; available: {ds.sequences('all')}")
    return list(seqs)


__all__ = ["Dataset", "SyntheticDataset", "build_dataset", "selected_sequences"]
