#!/usr/bin/env python3
"""
visualize_sample.py
===================
Load a sample from the dataset and plot sticker coordinates
colored by face to verify the geometry.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from src.utils import COLOR_HEX


def visualize_sample(npz_path, sample_idx=0):
    """Plot the sticker coordinates of a single sample, colored by face."""
    data = np.load(npz_path)
    states = data['states']               # (N, 54, 3)
    colors = data['colors']               # (N, 54)
    fold_angle = data['fold_angle']
    action = data['actions']

    coords = states[sample_idx]           # (54, 3)
    sticker_colors = colors[sample_idx]   # (54,)

    fig = plt.figure(figsize=(12, 5))

    # ── 3D view ───────────────────────────────────────────────────────
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    for i in range(54):
        face = sticker_colors[i]
        ax1.scatter(*coords[i], c=COLOR_HEX[face], s=80, edgecolors='k',
                    linewidths=0.5)

    ax1.set_title(f'Sample {sample_idx}\nFold angle: {fold_angle[sample_idx]:.2f} rad '
                  f'({np.degrees(fold_angle[sample_idx]):.1f}°)  '
                  f'Action: {int(action[sample_idx])}',
                  fontsize=11)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_box_aspect([1, 1, 1])

    # ── 2D unfolded view ──────────────────────────────────────────────
    ax2 = fig.add_subplot(1, 2, 2)
    _draw_unfolded_net(ax2, coords, sticker_colors)
    ax2.set_title('Unfolded view (face colors)', fontsize=11)
    ax2.set_aspect('equal')
    ax2.axis('off')

    plt.tight_layout()
    plt.show()


def _draw_unfolded_net(ax, coords_3d, sticker_colors):
    """Unfold the 3D coordinates back to face groups and draw."""
    face_centers_2d = {
        0: (0, 0),    # U
        1: (-1, 0),   # L
        2: (0, -1),   # F
        3: (1, 0),    # R
        4: (0, 1),    # B
        5: (0, -2),   # D
    }
    # Map sticker indices to face-local grid
    for i in range(54):
        face = i // 9
        row = (i % 9) // 3
        col = (i % 9) % 3
        cx, cy = face_centers_2d[face]
        # Local position within face (normalized to [-0.3, 0.3])
        lx = (col - 1) * 0.3
        ly = (1 - row) * 0.3
        ax.scatter(cx + lx, cy + ly, c=COLOR_HEX[sticker_colors[i]],
                   s=200, edgecolors='k', linewidths=1)
        ax.text(cx + lx, cy + ly, str(sticker_colors[i]),
                ha='center', va='center', fontsize=6)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Visualize a sample from the Rubik\'s cube dataset')
    parser.add_argument('npz_path', type=str, default='data/cube_train.npz',
                        nargs='?', help='Path to .npz file')
    parser.add_argument('--index', type=int, default=0,
                        help='Sample index to visualize')
    args = parser.parse_args()
    visualize_sample(args.npz_path, args.index)
