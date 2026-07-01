"""
utils.py
========
Utility functions for the Rubik's Cube world-modeling dataset.

Includes the transition generation function.
"""
import numpy as np
import torch
from src.cube_geometry_engine import CubeEnv, MOVE_LIST, MOVE_TO_IDX

# Color names for human-readable display
COLOR_NAMES = ['White', 'Orange', 'Green', 'Red', 'Blue', 'Yellow']
COLOR_HEX = ['#FFFFFF', '#FF8C00', '#00FF00', '#FF0000', '#0000FF', '#FFFF00']


def generate_transitions(num_samples=1000, angles_deg=None, max_scramble=10,
                         seed=None):
    """Generate (state, action, next_state) transition pairs.

    Creates shuffled cube states by applying random scrambles, then
    records one additional random move as the action.

    Args:
        num_samples: Number of transition pairs to generate.
        angles_deg: List of fold angles in degrees to sample from.
                    If None, defaults to [90] (fully folded cube).
        max_scramble: Maximum number of random scramble moves.
        seed: Random seed for reproducibility.

    Returns:
        dict with keys:
            'colors':       torch.long, shape (N, 54)
            'coords':       torch.float32, shape (N, 54, 3)
            'actions':      torch.long, shape (N, 1)
            'next_colors':  torch.long, shape (N, 54)
            'next_coords':  torch.float32, shape (N, 54, 3)
            'fold_angle':   torch.float32, shape (N,)
    """
    if seed is not None:
        np.random.seed(seed)

    if angles_deg is None:
        angles_deg = [90]
    angles_rad = np.array(angles_deg) * np.pi / 180.0

    data_colors, data_coords = [], []
    data_actions, data_next_colors, data_next_coords = [], [], []
    data_angles = []

    for _ in range(num_samples):
        angle = np.random.choice(angles_rad)
        env = CubeEnv(fold_angle=angle)

        # Random scramble
        scramble_len = np.random.randint(1, max_scramble + 1)
        for _ in range(scramble_len):
            move = np.random.choice(MOVE_LIST)
            env.step(move)

        state = env.get_state()
        move = np.random.choice(MOVE_LIST)
        next_state = env.step(move)

        data_colors.append(state['colors'])
        data_coords.append(state['coords'])
        data_actions.append([MOVE_TO_IDX[move]])
        data_next_colors.append(next_state['colors'])
        data_next_coords.append(next_state['coords'])
        data_angles.append(angle)

    return {
        'colors': torch.tensor(np.array(data_colors), dtype=torch.long),
        'coords': torch.tensor(np.array(data_coords), dtype=torch.float32),
        'actions': torch.tensor(np.array(data_actions), dtype=torch.long),
        'next_colors': torch.tensor(np.array(data_next_colors), dtype=torch.long),
        'next_coords': torch.tensor(np.array(data_next_coords), dtype=torch.float32),
        'fold_angle': torch.tensor(np.array(data_angles), dtype=torch.float32),
    }
