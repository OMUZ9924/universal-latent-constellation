# Architecture Deep Dive

## Overview

The Universal Latent Constellation framework converts raw satellite imagery into compact **Semantic Hash** vectors that enable constellation-wide consensus without ground station dependency.

## System Architecture

```
                    ┌─────────────────────────────┐
                    │      RAW SATELLITE DATA      │
                    │   (Optical / SAR / Hyper)    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │     PATCH EXTRACTION         │
                    │   64×64 tiles, 12+ bands     │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   SPATIAL GRAPH CONSTRUCTION │
                    │   - Grid (8×8 = 64 nodes)    │
                    │   - SLIC superpixels         │
                    │   - 4/8-connected edges       │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │      GRAPHSAGE ENCODER        │
                    │   - 3-layer message passing   │
                    │   - Neighbor sampling         │
                    │   - Global mean pooling       │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │    TEMPORAL ATTENTION          │
                    │   (multi-timestamp fusion)    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   HASH PROJECTION HEAD        │
                    │   MLP → 128-dim → L2 norm    │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │    128-dim SEMANTIC HASH      │
                    │        (512 bytes)            │
                    └─────────────────────────────┘
```

## Key Components

### 1. Patch-to-Graph Conversion

Satellite image patches are converted to graphs where:
- **Nodes** = spatial regions (grid cells or SLIC superpixels)
- **Edges** = spatial adjacency (4-connected or 8-connected)
- **Features** = mean spectral values per region

This graph representation captures spatial relationships that CNNs miss,
and is naturally invariant to rotation and scale.

### 2. GraphSAGE Message Passing

Three layers of SAGEConv aggregate neighborhood information:

```
h_v^(k) = σ(W · CONCAT(h_v^(k-1), MEAN({h_u^(k-1) : u ∈ N(v)})))
```

This is inductive — the model generalizes to unseen graph structures.

### 3. Temporal Attention

When multiple timestamps are available, multi-head self-attention
determines which observations are most informative:

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

Temporal position encodings distinguish time steps.

### 4. Cross-Modal Domain Adaptation

Adversarial training aligns optical and SAR hash distributions:
- **Discriminator**: tries to identify modality from hash
- **Encoders**: trained to fool discriminator
- **Alignment loss**: cosine similarity between co-registered pairs

Result: same location → same hash, regardless of sensor.

## Training Objectives

### Single-Modal
- **Reconstruction loss**: Autoencoder learns meaningful representations
- **Decorrelation loss**: Prevents hash dimension collapse
- **Contrastive loss**: Pulls same-class hashes together, pushes different apart

### Cross-Modal
- **Adversarial loss**: Modality-invariant hash distribution
- **Alignment loss**: Co-registered pair similarity
- **Reconstruction loss**: Per-modality reconstruction quality
