"""Uniform solid prisms, centered at the origin. X is up, Y depth, Z grip width."""

import numpy as np


def _section(kind):
    """Counterclockwise YZ section with unit spans, viewed from +X."""
    if kind == "box":
        return np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    if kind == "hex":
        return np.array([[-0.35, -0.5], [0.35, -0.5], [0.5, 0.0], [0.35, 0.5], [-0.35, 0.5], [-0.5, 0.0]])
    if kind == "oct":
        return np.array(
            [
                [-0.35, -0.5],
                [0.35, -0.5],
                [0.5, -0.35],
                [0.5, 0.35],
                [0.35, 0.5],
                [-0.35, 0.5],
                [-0.5, 0.35],
                [-0.5, -0.35],
            ]
        )
    if kind in ("round","round_s","round_l"):
        angle = np.arange(96) * (2 * np.pi / 96)
        return 0.5 * np.column_stack((np.cos(angle), np.sin(angle)))
    raise ValueError(f"Unknown upright shape {kind!r}")


def _positive(*values):
    if not all(np.isfinite(x) and x > 0 for x in values):
        raise ValueError("Dimensions and mass must be finite and positive")


def mesh(kind, height, width, depth):
    """Return (float32 vertices in metres, int32 outward triangle indices)."""
    _positive(height, width, depth)
    yz = _section(kind) * [depth, width]
    n = len(yz)
    vertices = np.empty((2 * n, 3), dtype=np.float32)
    vertices[:n, 0] = -height / 2
    vertices[n:, 0] = height / 2
    vertices[:n, 1:] = vertices[n:, 1:] = yz
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((i, j, n + j), (i, n + j, n + i)))
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (n, n + i, n + i + 1)))
    return vertices, np.asarray(faces, dtype=np.int32)


def inertia(kind, height, width, depth, mass):
    """Principal moments [Ixx, Iyy, Izz] in kg m² for the actual polygonal solid.

    Axis symmetry puts the center of mass at the origin. Integrating on the
    unit section before rescaling avoids dividing by a tiny physical area.
    """
    _positive(height, width, depth, mass)
    a = _section(kind)
    b = np.roll(a, -1, axis=0)
    area2 = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    # For triangle (0, a, b), mean u² = (a_u² + a_u*b_u + b_u²) / 6.
    moments = np.average(a * a + a * b + b * b, axis=0, weights=area2) / 6
    y2, z2 = moments * np.square([float(depth), float(width)])
    x2 = float(height) ** 2 / 12
    return mass * np.array([y2 + z2, x2 + z2, x2 + y2])
