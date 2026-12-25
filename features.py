import numpy as np


def normalize_landmarks(lm_xyz):

    pts = np.asarray(lm_xyz, dtype=float).reshape(21, 3)

    pts = pts - pts[0]

    scale = np.max(np.linalg.norm(pts[:, :2], axis=1)) + 1e-6

    return (pts / scale).flatten()