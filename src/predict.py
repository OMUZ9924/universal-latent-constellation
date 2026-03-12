"""
Inference entrypoint — load a trained encoder and generate semantic hashes.
"""

import argparse
import torch
import yaml
import json
from pathlib import Path

from .encoder import SemanticHashEncoder
from .evaluation.bandwidth_calc import compression_report


def predict(
    checkpoint_path: str,
    input_path: str = None,
    output_path: str = "outputs/predictions.json",
):
    """Load model and generate hashes for input data."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint.get("config", {})

    # Rebuild model
    encoder = SemanticHashEncoder(
        in_channels=config.get("n_channels", 12),
        hash_dim=config.get("hash_dim", 128),
        backbone=config.get("backbone", "cnn"),
        patch_size=config.get("patch_size", 64),
    ).to(device)
    encoder.load_state_dict(checkpoint["model_state_dict"])
    encoder.eval()

    # Load or generate input data
    if input_path and Path(input_path).exists():
        data = torch.load(input_path, weights_only=True)
    else:
        from .data.synthetic import generate_synthetic_patches
        data, labels, classes = generate_synthetic_patches(
            n_patches=20,
            patch_size=config.get("patch_size", 64),
            n_channels=config.get("n_channels", 12),
        )

    # Generate hashes
    with torch.no_grad():
        hashes = encoder.encode(data.to(device))

    # Save results
    output = {
        "n_patches": data.size(0),
        "hash_dim": hashes.size(1),
        "hash_size_bytes": encoder.hash_size_bytes(),
        "compression_ratio": f"{encoder.compression_ratio() * 100:.4f}%",
        "hashes": hashes.cpu().numpy().tolist(),
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Generated {data.size(0)} semantic hashes → {output_file}")
    print(compression_report(hash_dim=hashes.size(1)))

    return hashes


def main():
    parser = argparse.ArgumentParser(description="Generate semantic hashes")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default="outputs/predictions.json")
    args = parser.parse_args()

    predict(args.checkpoint, args.input, args.output)


if __name__ == "__main__":
    main()
