"""
cube_geometry_engine.py
=======================
Rubik's cube geometry engine.

Models a 3x3x3 Rubik's cube with parameterized fold angle (theta).
Computes 3D sticker coordinates by folding a 2D net into 3D using
hinge rotations at each face boundary. Precomputes move permutations
via 3D rotation matching at theta=pi/2 so that step() is O(1).

Face order (indices 0-5): U (0), L (1), F (2), R (3), B (4), D (5)
54 stickers: 9 per face in row-major order.

Usage:
    from src.cube_geometry_engine import CubeEnv
    env = CubeEnv(fold_angle=np.pi/2)
    state = env.get_state()       # {'colors': (54,), 'coords': (54, 3)}
    env.step('R')                  # apply clockwise R move
    next_state = env.get_state()
"""
import numpy as np


class CubeEnv:
    """Rubik's cube environment with parameterized fold angle."""

    def __init__(self, fold_angle=np.pi / 2):
        self.colors = np.zeros(54, dtype=np.int32)
        self.fold_angle = fold_angle
        self.flat_coords = self._generate_flat_coords()
        self.coords = self.get_3d_coords(self.fold_angle)
        self.reset()
        self.move_permutations = {}
        self._init_move_permutations()

    # ── Initialization ────────────────────────────────────────────────

    def reset(self):
        """Reset to solved state: each face gets a uniform color (0-5)."""
        for face in range(6):
            self.colors[face * 9: (face + 1) * 9] = face
        return self.get_state()

    def _generate_flat_coords(self):
        """2D net coordinates for all 54 stickers before folding.

        Net layout (top view, y-down):
                 U (0,0)
          L (-1,0) F (0,-1) R (1,0) B (0,1)
                 D (0,-2)
        """
        centers = [
            (0.0, 0.0),    # U — face 0
            (-1.0, 0.0),   # L — face 1
            (0.0, -1.0),   # F — face 2
            (1.0, 0.0),    # R — face 3
            (0.0, 1.0),    # B — face 4
            (0.0, -2.0),   # D — face 5
        ]
        coords = []
        for face in range(6):
            xc, yc = centers[face]
            for k in range(9):
                col = k % 3
                row = k // 3
                dx = (col - 1) / 3.0
                dy = (1 - row) / 3.0
                coords.append([xc + dx, yc + dy])
        return np.array(coords)  # (54, 2)

    # ── 3D Coordinate Computation ─────────────────────────────────────

    def get_3d_coords(self, theta):
        """Fold the 2D net into 3D at the given angle theta (radians).

        Face U stays at z=+0.5.
        Faces L/R/B/F hinge-rotate around their boundary edges.
        Face D uses a double-hinge (2*theta).
        """
        coords_3d = np.zeros((54, 3))
        for i in range(54):
            x_2d, y_2d = self.flat_coords[i]
            face = i // 9

            if face == 0:  # U — top face, fixed
                coords_3d[i] = [x_2d, y_2d, 0.5]

            elif face == 1:  # L — left, hinges along x=-0.5
                d = -0.5 - x_2d
                coords_3d[i] = [-0.5 - d * np.cos(theta),
                                y_2d,
                                0.5 - d * np.sin(theta)]

            elif face == 3:  # R — right, hinges along x=+0.5
                d = x_2d - 0.5
                coords_3d[i] = [0.5 + d * np.cos(theta),
                                y_2d,
                                0.5 - d * np.sin(theta)]

            elif face == 4:  # B — back, hinges along y=+0.5
                d = y_2d - 0.5
                coords_3d[i] = [x_2d,
                                0.5 + d * np.cos(theta),
                                0.5 - d * np.sin(theta)]

            elif face == 2:  # F — front, hinges along y=-0.5
                d = -0.5 - y_2d
                coords_3d[i] = [x_2d,
                                -0.5 - d * np.cos(theta),
                                0.5 - d * np.sin(theta)]

            elif face == 5:  # D — bottom, double hinge
                d = -1.5 - y_2d
                hy = -0.5 - np.cos(theta)
                hz = 0.5 - np.sin(theta)
                coords_3d[i] = [x_2d,
                                hy - d * np.cos(2 * theta),
                                hz - d * np.sin(2 * theta)]

        return coords_3d

    # ── Move System ───────────────────────────────────────────────────

    @staticmethod
    def _rotate_vector(p, n, angle):
        """Rotate vector p around axis n by angle (Rodrigues' formula)."""
        n = n / np.linalg.norm(n)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        return (p * cos_a + np.cross(n, p) * sin_a +
                n * np.dot(n, p) * (1.0 - cos_a))

    def _init_move_permutations(self):
        """Precompute sticker permutation for all 12 moves.

        Uses 3D rotation matching at theta=pi/2 (fully folded cube).
        """
        positions = self.get_3d_coords(np.pi / 2)

        moves = {
            'U': {'normal': np.array([0, 0, 1]),  'filter': lambda p: p[2] > 0.2},
            'D': {'normal': np.array([0, 0, -1]), 'filter': lambda p: p[2] < -0.2},
            'L': {'normal': np.array([-1, 0, 0]), 'filter': lambda p: p[0] < -0.2},
            'R': {'normal': np.array([1, 0, 0]),  'filter': lambda p: p[0] > 0.2},
            'F': {'normal': np.array([0, -1, 0]), 'filter': lambda p: p[1] < -0.2},
            'B': {'normal': np.array([0, 1, 0]),  'filter': lambda p: p[1] > 0.2},
        }

        for name, config in moves.items():
            perm = np.arange(54)
            slice_indices = [idx for idx in range(54)
                             if config['filter'](positions[idx])]

            rotated = []
            for idx in slice_indices:
                rot_p = self._rotate_vector(positions[idx],
                                            config['normal'], -np.pi / 2)
                rotated.append((idx, rot_p))

            for idx, rot_p in rotated:
                min_dist = float('inf')
                best_idx = -1
                for other_idx in slice_indices:
                    dist = np.sum((rot_p - positions[other_idx]) ** 2)
                    if dist < min_dist:
                        min_dist = dist
                        best_idx = other_idx
                perm[best_idx] = idx

            self.move_permutations[name] = perm
            # Counter-clockwise is the inverse permutation
            ccw_perm = np.arange(54)
            ccw_perm[perm] = np.arange(54)
            self.move_permutations[name + "'"] = ccw_perm

    # ── Environment Step ──────────────────────────────────────────────

    def step(self, move):
        """Apply a move and return the new state.

        Args:
            move: String like 'R', "U'", 'F', etc. (12 possible moves)

        Returns:
            dict with 'colors' (np.int32, shape (54,)) and
                       'coords' (np.float64, shape (54, 3))
        """
        if move not in self.move_permutations:
            raise ValueError(f"Unknown move: {move}")
        perm = self.move_permutations[move]
        self.colors = self.colors[perm]
        return self.get_state()

    def get_state(self):
        """Return current state without modifying the environment."""
        return {
            'colors': self.colors.copy(),
            'coords': self.coords.copy(),
        }

    def is_solved(self):
        """Check if the cube is in solved state (all faces uniform)."""
        for face in range(6):
            face_colors = self.colors[face * 9: (face + 1) * 9]
            if not np.all(face_colors == face_colors[0]):
                return False
        return True


# ── Constants ─────────────────────────────────────────────────────────

MOVE_LIST = ['U', "U'", 'D', "D'", 'L', "L'", 'R', "R'", 'F', "F'", 'B', "B'"]
MOVE_TO_IDX = {m: i for i, m in enumerate(MOVE_LIST)}
NUM_STICKERS = 54
NUM_FACES = 6
STICKERS_PER_FACE = 9
NUM_MOVES = 12
