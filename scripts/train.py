import argparse
import yaml

from data import LogoDetDataset, get_transforms
from model import LogoDetector
from training import Trainer


def main(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    transform = get_transforms(
        image_size=cfg["data"]["image_size"],
        mean=cfg["data"]["mean"],
        std=cfg["data"]["std"],
    )
    dataset = LogoDetDataset(
        split="train",
        num_samples=cfg["data"]["train_samples"],
        transform=transform,
    )
    model = LogoDetector(backbone_channels=cfg["model"]["backbone_channels"])
    trainer = Trainer(model, dataset, cfg)
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
