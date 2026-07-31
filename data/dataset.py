import torch
from torch.utils.data import IterableDataset
from datasets import load_dataset


class LogoDetDataset(IterableDataset):
    """Streams LogoDet-3K and yields (image_tensor, label, bbox_tensor)."""

    def __init__(self, split="train", num_samples=15000, transform=None):
        self.split = split
        self.num_samples = num_samples
        self.transform = transform

    def __iter__(self):
        ds = load_dataset("axonstan/LogoDet-3K", split=self.split, streaming=True)
        count = 0
        for sample in ds:
            if count >= self.num_samples:
                break
            image = sample["image"].convert("RGB")
            w, h = image.size
            bbox = sample.get("bbox") or [0, 0, w, h]
            label = 1.0  # every sample in LogoDet-3K contains a logo

            if self.transform:
                image = self.transform(image)

            bbox_norm = torch.tensor(
                [bbox[0] / w, bbox[1] / h, bbox[2] / w, bbox[3] / h],
                dtype=torch.float32,
            )
            yield image, torch.tensor([label], dtype=torch.float32), bbox_norm
            count += 1
