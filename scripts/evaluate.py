import argparse
import pandas as pd


def main(csv_path):
    df = pd.read_csv(csv_path)
    total = len(df)
    detected = df["logo_detected"].sum()
    print(f"Total images: {total}")
    print(f"Logos detected: {detected} ({detected/total:.1%})")
    print(f"No logo: {total-detected} ({(total-detected)/total:.1%})")
    print(f"Avg confidence: {df['confidence_score'].mean():.3f}")
    print(f"Max confidence: {df['confidence_score'].max():.3f}")
    print(f"Min confidence: {df['confidence_score'].min():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="outputs/results/predictions.csv")
    args = parser.parse_args()
    main(args.csv)
