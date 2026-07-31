import csv
import os


def write_results_csv(records, out_path):
    """records: list of dicts with id, laion_url, logo_detected, confidence_score, bounding_box"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = ["id", "laion_url", "logo_detected", "confidence_score", "bounding_box"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def denormalize_bbox(bbox_norm, width, height):
    xmin, ymin, xmax, ymax = bbox_norm
    return [xmin * width, ymin * height, xmax * width, ymax * height]
