import json
from pathlib import Path

import torch
import torchvision
from torch.utils.data import Dataset

from data.dataset import IMAGENET_MEAN, IMAGENET_STD

ACTION_LIST = [
    "add",
    "drop",
    "rubber",
    "metal",
    "brown",
    "yellow",
    "gray",
    "blue",
    "red",
    "green",
    "purple",
    "cyan",
]


def _list_files(directory: Path) -> list[Path]:
    """Return all entries in `directory` sorted alphabetically."""
    return sorted(p for p in directory.iterdir())


class ClevrChange(Dataset):
    """Modified fixed-viewpoint CLEVR-Change dataset (Section V-b).

    Expected directory structure:

        root/images/*.png          (pre-change scenes)
        root/change_images/*.png   (post-change scenes)
        root/scenes/*.json         (scene transformation metadata)

    Contains 12 discrete action classes covering object insertions (`add`),
    removals (`drop`), material changes (`rubber`, `metal`), and color changes
    (8 CLEVR colors). Uses a deterministic 80% / 10% / 10% split across sorted
    scenes for `train`, `val`, and `test`.

    `__getitem__` returns `(before_img, after_img, action_idx)` resized to
    512x512 and ImageNet-normalized, matching `MontageDataset`.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        verbose: bool = True,
    ):
        super().__init__()

        self.action_names = list(ACTION_LIST)
        self.number_actions = len(self.action_names)

        root = Path(root_dir)
        before_path = root / "images"
        after_path = root / "change_images"
        labels_path = root / "scenes"

        self.before_images = _list_files(before_path)
        self.after_images = _list_files(after_path)
        self.labels = self.extract_change_values(_list_files(labels_path))

        if len(self.before_images) != len(self.after_images) or len(
            self.before_images
        ) != len(self.labels):
            print("Warning! Data count mismatch!")

        n = len(self.before_images)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)

        split_lower = split.lower()
        if split_lower == "train":
            self.before_images = self.before_images[:train_end]
            self.after_images = self.after_images[:train_end]
            self.labels = self.labels[:train_end]
        elif split_lower in ("val", "validation"):
            self.before_images = self.before_images[train_end:val_end]
            self.after_images = self.after_images[train_end:val_end]
            self.labels = self.labels[train_end:val_end]
        elif split_lower == "test":
            self.before_images = self.before_images[val_end:]
            self.after_images = self.after_images[val_end:]
            self.labels = self.labels[val_end:]
        else:
            raise ValueError(
                f"split must be 'train', 'val'/'validation', or 'test', got '{split}'"
            )

        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((512, 512)),
            torchvision.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        if verbose:
            print(
                f"[ClevrChange] split='{split}' | "
                f"{len(self.action_names)} actions | {len(self.before_images)} samples"
            )

    @staticmethod
    def extract_change_values(json_paths: list[Path]) -> list[str]:
        """Extract the discrete action name from each CLEVR-Change scene JSON file."""
        results = []

        for json_path in json_paths:
            try:
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)

                change = data.get("change", {})
                change_type = change.get("type")

                if not isinstance(change_type, str):
                    continue

                if change_type in {"color", "material"}:
                    value = change.get("after")
                    if isinstance(value, str):
                        results.append(value)
                else:
                    results.append(change_type)

            except (FileNotFoundError, json.JSONDecodeError, OSError) as e:
                print(f"Error reading {json_path}: {e}")

        return results

    def __len__(self) -> int:
        return len(self.before_images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_idx = ACTION_LIST.index(self.labels[idx])
        before = (
            torchvision.io.read_image(
                str(self.before_images[idx]), torchvision.io.ImageReadMode.RGB
            )
            / 255.0
        )
        after = (
            torchvision.io.read_image(
                str(self.after_images[idx]), torchvision.io.ImageReadMode.RGB
            )
            / 255.0
        )

        return (
            self.transform(before),
            self.transform(after),
            torch.tensor(action_idx),
        )
