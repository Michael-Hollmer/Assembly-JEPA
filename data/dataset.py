import random
from pathlib import Path

import torch
import torchvision
from torch.utils.data import Dataset

# Supported image file extensions and ImageNet normalization constants
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _list_images(directory: Path) -> list[Path]:
    """Return all image files in `directory` sorted alphabetically.

    Alphabetical sorting ensures identically named files in `Before/` and
    `After/` align at the same list index and are paired accurately.
    """
    return sorted(
        p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )


class MontageDataset(Dataset):
    """Dataset of (before, after, action) assembly transition pairs (Section V).

    Expected directory structure:

        root/<Action>/Before/<Position>/*.jpg
        root/<Action>/After/<Position>/*.jpg

    Each `<Position>` directory starts with an assembly identifier prefix up to
    the first underscore (e.g., `Schaltschrank1_CrossScrew.1_run_001` ->
    `Schaltschrank1`), which is used to split samples across unseen assemblies
    into disjoint train, validation, and test sets.

    The flat sample index is constructed once during initialization and shuffled
    deterministically with a dedicated RNG (`random.Random(0)`), leaving global
    random state untouched.

    `__getitem__` returns `(before_img, after_img, action_idx)` where both images
    are resized to 512x512 and ImageNet-normalized.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        train_cabinets: list[str] | None = None,
        val_cabinets: list[str] | None = None,
        test_cabinets: list[str] | None = None,
        verbose: bool = False,
    ):
        super().__init__()

        active_cabinets = self._active_cabinets(
            split, train_cabinets, val_cabinets, test_cabinets
        )

        # Sort action directories deterministically so `action_idx` is identical
        # across train, validation, and test dataset instances.
        root = Path(root_dir)
        action_dirs = sorted(
            d for d in root.iterdir() if d.is_dir() and "git" not in d.name
        )
        self.action_names = [d.name for d in action_dirs]

        self.samples: list[tuple[int, Path, Path]] = []
        for action_idx, action_dir in enumerate(action_dirs):
            for pos_dir in sorted((action_dir / "Before").iterdir()):
                if not pos_dir.is_dir():
                    continue
                cabinet = pos_dir.name.split("_")[0]
                if active_cabinets is not None and cabinet not in active_cabinets:
                    continue

                before_imgs = _list_images(pos_dir)
                after_imgs = _list_images(action_dir / "After" / pos_dir.name)
                for i in range(min(len(before_imgs), len(after_imgs))):
                    self.samples.append((action_idx, before_imgs[i], after_imgs[i]))

        if not self.samples:
            raise ValueError(
                f"No samples found for split='{split}' "
                f"(active cabinets: {sorted(active_cabinets or [])})."
            )

        # Deterministic shuffle using an isolated RNG (does not affect global RNG state)
        random.Random(0).shuffle(self.samples)

        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((512, 512)),
            torchvision.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        if verbose:
            print(
                f"[MontageDataset] split='{split}' | "
                f"{len(self.action_names)} actions | {len(self.samples)} samples"
            )

    @staticmethod
    def _active_cabinets(
        split: str,
        train_cabinets: list[str] | None,
        val_cabinets: list[str] | None,
        test_cabinets: list[str] | None,
    ) -> set[str] | None:
        """Resolve the set of cabinet prefixes for `split` (or `None` to load all).

        Verifies that train, validation, and test cabinet sets are mutually disjoint.
        """
        if train_cabinets is None and val_cabinets is None and test_cabinets is None:
            return None

        train_set = set(train_cabinets or [])
        val_set = set(val_cabinets or [])
        test_set = set(test_cabinets or [])

        if train_set & val_set:
            raise ValueError(
                f"Data leakage: cabinets in both train and val: {sorted(train_set & val_set)}"
            )
        if train_set & test_set:
            raise ValueError(
                f"Data leakage: cabinets in both train and test: {sorted(train_set & test_set)}"
            )
        if val_set & test_set:
            raise ValueError(
                f"Data leakage: cabinets in both val and test: {sorted(val_set & test_set)}"
            )

        split_lower = split.lower()
        if split_lower == "train":
            return train_set
        if split_lower in ("val", "validation"):
            return val_set
        if split_lower == "test":
            return test_set

        raise ValueError(
            f"split must be 'train', 'val'/'validation', or 'test', got '{split}'"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_idx, before_path, after_path = self.samples[idx]

        before = (
            torchvision.io.read_image(
                str(before_path), torchvision.io.ImageReadMode.RGB
            )
            / 255.0
        )
        after = (
            torchvision.io.read_image(
                str(after_path), torchvision.io.ImageReadMode.RGB
            )
            / 255.0
        )

        return (
            self.transform(before),
            self.transform(after),
            torch.tensor(action_idx),
        )
