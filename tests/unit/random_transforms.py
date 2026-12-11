"""Seeded random rigid transforms shared by the extraction mutation-resistance tests."""

import numpy as np
from scipy.spatial.transform import Rotation

# Arbitrary fixed seed: only makes the "random" transforms reproducible, no value is tuned to it.
RANDOM_SEED = 20240611
# Float64 algebra with a handful of products: 1e-9 leaves ~6 orders of margin over rounding.
ALGEBRA_TOLERANCE = 1e-9


def random_rotation(rng, maximum_angle=np.pi - 0.3):
    """Rotation about a random unit axis by a random angle in (0.3, maximum_angle).

    Args:
        rng: numpy Generator.
        maximum_angle: Upper bound of the angle in radians.

    Returns:
        scipy Rotation. The 0.3 rad floor keeps it far from identity so a transpose is detectable.
    """
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    return Rotation.from_rotvec(axis * rng.uniform(0.3, maximum_angle))


def random_pose(rng):
    """Random rigid (rotation, translation) pair plus the 4x4 matrix built from them."""
    rotation = random_rotation(rng)
    translation = rng.uniform(-5.0, 5.0, size=3)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.as_matrix()
    matrix[:3, 3] = translation
    return rotation.as_matrix(), translation, matrix
