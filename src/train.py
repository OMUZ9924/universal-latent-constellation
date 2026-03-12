"""
Training entrypoint for the semantic hash encoder.

Supports:
  - Single-modal training (reconstruction + hash quality)
  - Cross-modal training (optical ↔ SAR domain adaptation)
"""

import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from .encoder import SemanticHashEncoder
from .encoder.autoencoder import CNNAutoEncoderLoss
from .data.synthetic import SyntheticEODataset
from .evaluation.hash_quality import hash_collision_rate, discriminability_score


def train_single_modal(config: dict):
    """Train a single-modal semantic hash encoder."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data
    dataset = SyntheticEODataset(
        n_samples=config.get("n_samples", 500),
        patch_size=config.get("patch_size", 64),
        n_channels=config.get("n_channels", 12),
        n_classes=config.get("n_classes", 4),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=True,
        num_workers=0,
    )

    # Model
    encoder = SemanticHashEncoder(
        in_channels=config.get("n_channels", 12),
        hash_dim=config.get("hash_dim", 128),
        backbone=config.get("backbone", "cnn"),
        patch_size=config.get("patch_size", 64),
    ).to(device)

    # Loss & optimizer
    criterion = CNNAutoEncoderLoss(
        recon_weight=config.get("recon_weight", 1.0),
        hash_weight=config.get("hash_weight", 0.1),
    )
    optimizer = torch.optim.Adam(
        encoder.parameters(), lr=config.get("lr", 1e-3)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.get("epochs", 50)
    )

    # Training loop
    output_dir = Path(config.get("output_dir", "outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    epochs = config.get("epochs", 50)

    for epoch in range(epochs):
        encoder.train()
        total_loss = 0
        all_hashes = []
        all_labels = []

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_patches, batch_labels in pbar:
            batch_patches = batch_patches.to(device)

            # Forward (full autoencoder pass for CNN)
            if hasattr(encoder.backbone, "forward_full"):
                h, x_recon = encoder.backbone.forward_full(batch_patches)
                loss = criterion(batch_patches, x_recon, h)
            else:
                h = encoder(batch_patches)
                # For GraphSAGE, use contrastive loss
                loss = _contrastive_loss(h, batch_labels.to(device))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            all_hashes.append(h.detach().cpu())
            all_labels.append(batch_labels)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / len(dataloader)

        # Evaluate hash quality
        all_hashes = torch.cat(all_hashes)
        all_labels = torch.cat(all_labels)
        collision_stats = hash_collision_rate(all_hashes, all_labels)
        disc_score = discriminability_score(all_hashes, all_labels)

        print(
            f"  Epoch {epoch+1}: loss={avg_loss:.4f}, "
            f"same_sim={collision_stats['same_class_similarity_mean']:.3f}, "
            f"diff_sim={collision_stats['diff_class_similarity_mean']:.3f}, "
            f"discriminability={disc_score:.3f}"
        )

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": encoder.state_dict(),
                    "loss": avg_loss,
                    "config": config,
                },
                output_dir / "best_model.pt",
            )

    print(f"\nTraining complete. Best model saved to {output_dir / 'best_model.pt'}")
    return encoder


def _contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Supervised contrastive loss for hash learning."""
    embeddings = nn.functional.normalize(embeddings, dim=-1)
    sim_matrix = embeddings @ embeddings.T / temperature

    # Mask: positive pairs (same class)
    mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    mask.fill_diagonal_(False)

    # Log-softmax per row, then average over positive pairs
    log_prob = sim_matrix - torch.logsumexp(sim_matrix, dim=1, keepdim=True)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
    loss = -(log_prob * mask.float()).sum() / mask.sum()
    return loss


def main():
    parser = argparse.ArgumentParser(description="Train semantic hash encoder")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        config = {}

    # CLI overrides
    if args.backbone:
        config["backbone"] = args.backbone
    if args.epochs:
        config["epochs"] = args.epochs
    if args.lr:
        config["lr"] = args.lr

    train_single_modal(config)


if __name__ == "__main__":
    main()
