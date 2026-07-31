import argparse
import yaml
import torch
from datasets import load_dataset

from data import get_transforms
from model import LogoDetector
from inference import InferencePipeline, write_results_csv


def main(config_path, checkpoint_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    transform = get_transforms(
        image_size=cfg["data"]["image_size"],
        mean=cfg["data"]["mean"],
        std=cfg["data"]["std"],
    )
    model = LogoDetector(backbone_channels=cfg["model"]["backbone_channels"])
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))

    pipeline = InferencePipeline(
        model, transform,
        num_workers=cfg["inference"]["num_workers"],
        timeout=cfg["inference"]["timeout_sec"],
    )

    ds = load_dataset(cfg["inference"]["eval_dataset"], split="train", streaming=True)
    num_images = cfg["inference"]["num_images"]

    records = []
    for i, sample in enumerate(ds):
        if i >= num_images:
            break
        url = sample.get("url") or sample.get("URL")
        result = pipeline.predict(url)
        if result is None:
            continue
        records.append({
            "id": i,
            "laion_url": url,
            "logo_detected": result["logo_detected"],
            "confidence_score": round(result["confidence_score"], 4),
            "bounding_box": result["bounding_box"],
        })
        if i % 500 == 0:
            print(f"Processed {i}/{num_images}")

    write_results_csv(records, cfg["inference"]["results_csv"])
    print(f"Saved {len(records)} predictions to {cfg['inference']['results_csv']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    main(args.config, args.checkpoint)
