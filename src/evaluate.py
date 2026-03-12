"""
Evaluation entrypoint — load a trained model and run full evaluation.
"""

import argparse
import torch
import yaml
from pathlib import Path

from .encoder import SemanticHashEncoder
from .data.synthetic import SyntheticEODataset
from .evaluation.hash_quality import hash_collision_rate, discriminability_score, hash_entropy
from .evaluation.bandwidth_calc import compression_report


def evaluate(checkpoint_path: str, config: dict = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = config or checkpoint.get("config", {})

    encoder = SemanticHashEncoder(
        in_channels=config.get("n_channels", 12),
        hash_dim=config.get("hash_dim", 128),
        backbone=config.get("backbone", "cnn"),
        patch_size=config.get("patch_size", 64),
    ).to(device)
    encoder.load_state_dict(checkpoint["model_state_dict"])
    encoder.eval()

    dataset = SyntheticEODataset(
        n_samples=200,
        patch_size=config.get("patch_size", 64),
        n_channels=config.get("n_channels", 12),
    )

    patches = dataset.patches.to(device)
    labels = dataset.labels

    with torch.no_grad():
        hashes = encoder.encode(patches).cpu()

    stats = hash_collision_rate(hashes, labels)
    disc = discriminability_score(hashes, labels)
    entropy = hash_entropy(hashes)

    print("\n=== Evaluation Results ===")
    print(f"Checkpoint:           {checkpoint_path}")
    print(f"Epoch:                {checkpoint.get('epoch', 'N/A')}")
    print(f"Hash dim:             {hashes.size(1)}")
    print(f"Same-class sim:       {stats['same_class_similarity_mean']:.4f}")
    print(f"Diff-class sim:       {stats['diff_class_similarity_mean']:.4f}")
    print(f"Collision rate:       {stats['collision_rate']:.6f}")
    print(f"Discriminability:     {disc:.4f}")
    print(f"Hash entropy:         {entropy:.4f} bits/dim")
    print(compression_report(hash_dim=hashes.size(1)))


def main():
    parser = argparse.ArgumentParser(description="Evaluate semantic hash encoder")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint)


if __name__ == "__main__":
    main()
