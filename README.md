# Rubik's Cube World-Modeling Dataset

This repository contains the Rubik's Cube world-modeling dataset.

## Task

**Next-state prediction** on a 3×3×3 Rubik's Cube with a **continuous fold angle**.
Given the current cube state (sticker colors + 3D coordinates) and a discrete rotation
action, predict the next state (colors + coordinates) after that action at the same
fold angle. Models must generalize to **unseen fold angles** not seen during training.

## Dataset Specification

### Splits

| Split  | Samples | Angles (degrees) | Description |
|--------|---------|------------------|-------------|
| Train  | 6,000   | {0, 20, 40, 60, 80} | Seen during training |
| Val    | 1,200   | {10, 30, 50, 70, 90} | Unseen interpolated angles |
| Test   | 1,200   | {10, 30, 50, 70, 90} | Same unseen angles as val |

> [!NOTE]
> **Why do the validation and test splits share the same angles?**
> While the validation and test splits evaluate on the same unseen fold-angle distribution, they consist of completely disjoint samples. They are generated using different random seeds and scrambles, resulting in different sticker color patterns, coordinate layouts, and transition states. This ensures the test split is a clean, held-out set to verify generalization and prevent validation overfitting.

Angles are stored in **radians** in the dataset files.

### Scramble Protocol

Each sample starts from a solved cube, applies a random scramble of 1–10 moves
(uniformly sampled), then records one additional random move as the **action**.
The 12 possible actions are: `U, U', D, D', L, L', R, R', F, F', B, B'`.

### Cube Representation

Each cube has **54 sticker tokens** (6 faces × 9 stickers). Faces are ordered as:

| Index | Face | Color ID |
|-------|------|----------|
| 0 | U (up) | 0 |
| 1 | L (left) | 1 |
| 2 | F (front) | 2 |
| 3 | R (right) | 3 |
| 4 | B (back) | 4 |
| 5 | D (down) | 5 |

Within each face, stickers are in row-major order (top-left to bottom-right).

## File Format

Each `.npz` file contains the following arrays:

| Field | Shape | dtype | Description |
|-------|-------|-------|-------------|
| `states` | (N, 54, 3) | float32 | Current sticker 3D coordinates |
| `colors` | (N, 54) | int64 | Current sticker color IDs (0–5) |
| `actions` | (N,) | int64 | Discrete action index (0–11, see `MOVE_LIST`) |
| `fold_angle` | (N,) | float32 | Fold angle in radians |
| `next_states` | (N, 54, 3) | float32 | Next sticker 3D coordinates after action |
| `next_colors` | (N, 54) | int64 | Next sticker color IDs after action |

## Loading the Dataset

### NumPy

```python
import numpy as np

data = np.load('data/cube_train.npz')
states = data['states']           # (6000, 54, 3)
colors = data['colors']           # (6000, 54)
actions = data['actions']         # (6000,)
fold_angle = data['fold_angle']   # (6000,)
next_states = data['next_states'] # (6000, 54, 3)
next_colors = data['next_colors'] # (6000, 54)
```

### PyTorch

```python
import torch
import numpy as np

data = np.load('data/cube_train.npz')
dataset = torch.utils.data.TensorDataset(
    torch.from_numpy(data['states']),
    torch.from_numpy(data['colors']).long(),
    torch.from_numpy(data['actions']).long(),
    torch.from_numpy(data['next_states']),
    torch.from_numpy(data['next_colors']).long(),
)
loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)
```

## Visualizing a Sample

```bash
python scripts/visualize_sample.py data/cube_train.npz --index 0
```

## Regenerating the Dataset

```bash
python scripts/generate_cube_dataset.py --seed 42
```

Use `--seed` to control reproducibility. Different seeds produce different scramble
sequences while preserving the same statistics.

## Geometry Engine

The `src/cube_geometry_engine.py` module implements the exact geometry, including the fold-angle parameterization that maps a 2D net to 3D
coordinates via hinge rotations.

```python
from src.cube_geometry_engine import CubeEnv

env = CubeEnv(fold_angle=0.5)  # angle in radians
state = env.get_state()
env.step('R')
next_state = env.get_state()
```

## Action Mapping

| Index | Move | Description |
|-------|------|-------------|
| 0 | U | Up face clockwise |
| 1 | U' | Up face counter-clockwise |
| 2 | D | Down face clockwise |
| 3 | D' | Down face counter-clockwise |
| 4 | L | Left face clockwise |
| 5 | L' | Left face counter-clockwise |
| 6 | R | Right face clockwise |
| 7 | R' | Right face counter-clockwise |
| 8 | F | Front face clockwise |
| 9 | F' | Front face counter-clockwise |
| 10 | B | Back face clockwise |
| 11 | B' | Back face counter-clockwise |


## License

This project is released under the MIT License. See `LICENSE` for details.
