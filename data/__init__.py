from pathlib import Path
from torch.utils.data import Dataset

from data.clevr_change import ClevrChange
from data.dataset import MontageDataset

DATASET_CHOICES = ("control_cabinets", "clevr_change")


def load_dataset_split(
    dataset_name: str,
    data_root: str | Path,
    split: str,
    verbose: bool = True,
) -> Dataset:
    """Instantiate a dataset split for either Control Cabinets or Modified CLEVR-Change."""
    if dataset_name == "control_cabinets":
        train_cabinets = [f"Schaltschrank{i}" for i in range(1, 9)]
        val_cabinets = ["Schaltschrank9"]
        test_cabinets = ["Schaltschrank10"]
        return MontageDataset(
            data_root,
            split=split,
            train_cabinets=train_cabinets,
            val_cabinets=val_cabinets,
            test_cabinets=test_cabinets,
            verbose=verbose,
        )
    if dataset_name == "clevr_change":
        return ClevrChange(data_root, split=split, verbose=verbose)

    raise ValueError(
        f"Unknown dataset '{dataset_name}'. Expected one of {DATASET_CHOICES}."
    )


__all__ = [
    "ClevrChange",
    "DATASET_CHOICES",
    "MontageDataset",
    "load_dataset_split",
]
