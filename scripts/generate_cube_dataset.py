#!/usr/bin/env python3
"""
generate_cube_dataset.py
========================
Generate the Rubik's Cube world-modeling dataset.

Produces three .npz files:
    data/cube_train.npz  — 6,000 training samples
    data/cube_val.npz    — 1,200 validation samples
    data/cube_test.npz   — 1,200 test samples (optional, same as val angles)

Training angles:     {0, 20, 40, 60, 80} degrees
Validation angles:   {10, 30, 50, 70, 90} degrees
Test angles:         {10, 30, 50, 70, 90} degrees (same as validation)

Each sample stores:
    states:       float32 (N, 54, 3)  — current sticker coordinates
    colors:       int64   (N, 54)     — current sticker color IDs
    actions:      int64   (N,)        — discrete rotation action index (0-11)
    fold_angle:   float32 (N,)        — fold angle in radians
    next_states:  float32 (N, 54, 3)  — next sticker coordinates
    next_colors:  int64   (N, 54)     — next sticker color IDs

Usage:
    python scripts/generate_cube_dataset.py
    python scripts/generate_cube_dataset.py --seed 42
"""
import argparse
import sys
from pathlib import Path

import numpy as np

# Add parent directory to path so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import generate_transitions


def save_split(data, path):
    """Save a dataset split to .npz with the canonical field names."""
    np.savez_compressed(
        path,
        states=data['coords'].numpy(),           # (N, 54, 3)
        colors=data['colors'].numpy(),            # (N, 54)
        actions=data['actions'].numpy().squeeze(-1),  # (N,)
        fold_angle=data['fold_angle'].numpy(),    # (N,)
        next_states=data['next_coords'].numpy(),  # (N, 54, 3)
        next_colors=data['next_colors'].numpy(),  # (N, 54)
    )
    print(f"  Saved {data['colors'].shape[0]:,} samples → {path}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate the Rubik\'s Cube world-modeling dataset')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--data-dir', type=str, default='data',
                        help='Output directory for .npz files')
    parser.add_argument('--train-size', type=int, default=6000,
                        help='Number of training samples')
    parser.add_argument('--val-size', type=int, default=1200,
                        help='Number of validation samples')
    parser.add_argument('--test-size', type=int, default=1200,
                        help='Number of test samples')
    parser.add_argument('--max-scramble', type=int, default=10,
                        help='Maximum scramble moves')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_angles = [0, 20, 40, 60, 80]
    val_angles = [10, 30, 50, 70, 90]

    print(f"Rubik's Cube World-Modeling Dataset Generator")
    print(f"  Seed:           {args.seed}")
    print(f"  Train angles:   {train_angles}")
    print(f"  Val/Test angles: {val_angles}")
    print(f"  Max scramble:   {args.max_scramble} moves")
    print()

    # ── Training set ──────────────────────────────────────────────────
    print("Generating training set...")
    train_data = generate_transitions(
        num_samples=args.train_size,
        angles_deg=train_angles,
        max_scramble=args.max_scramble,
        seed=args.seed,
    )
    save_split(train_data, data_dir / 'cube_train.npz')

    # ── Validation set (different seed, unseen angles) ────────────────
    print("\nGenerating validation set...")
    val_data = generate_transitions(
        num_samples=args.val_size,
        angles_deg=val_angles,
        max_scramble=args.max_scramble,
        seed=args.seed + 1,
    )
    save_split(val_data, data_dir / 'cube_val.npz')

    # ── Test set (optional, same unseen angles as val) ────────────────
    print("\nGenerating test set...")
    test_data = generate_transitions(
        num_samples=args.test_size,
        angles_deg=val_angles,
        max_scramble=args.max_scramble,
        seed=args.seed + 2,
    )
    save_split(test_data, data_dir / 'cube_test.npz')

    print("\nDone! Dataset generated successfully.")
    print(f"\nQuick verification:")
    print(f"  cube_train.npz: states {train_data['coords'].shape}, "
          f"colors {train_data['colors'].shape}")
    print(f"  cube_val.npz:   states {val_data['coords'].shape}, "
          f"colors {val_data['colors'].shape}")
    print(f"  cube_test.npz:  states {test_data['coords'].shape}, "
          f"colors {test_data['colors'].shape}")


if __name__ == '__main__':
    main()
