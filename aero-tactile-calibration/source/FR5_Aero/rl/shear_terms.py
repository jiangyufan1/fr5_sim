"""Unfiltered shear terms for the five 10-by-6 fingertip arrays."""

import numpy as np


def vector_forces(taxels, axes):
    """Sum tangential forces in each finger's distal frame, returning (...,5,3) N.

    The rows of axes[finger,row,col] are the local taxel basis expressed in
    the distal frame. Only the two tangent rows contribute to the resultant.
    """
    force = np.asarray(taxels, dtype=float)
    basis = np.asarray(axes, dtype=float)
    if force.shape[-4:] != (5, 10, 6, 3) or basis.shape != (5, 10, 6, 3, 3):
        raise ValueError("Expected (...,5,10,6,3) forces and (5,10,6,3,3) taxel bases")
    return np.einsum("...frci,frcij->...fj", force[..., :2], basis[..., :2, :])


def rates(vec, prev, dt=.025):
    """Per-finger norm of the vector change divided by elapsed seconds, in N/s."""
    current = np.asarray(vec, dtype=float)
    previous = np.asarray(prev, dtype=float)
    if current.shape[-2:] != (5, 3) or previous.shape[-2:] != (5, 3):
        raise ValueError("Expected (...,5,3) distal force vectors")
    if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0.:
        raise ValueError("dt must be finite and positive")
    return np.linalg.norm(current - previous, axis=-1) / dt


# Each 25 ms step uses 12 sensor samples, each averaged over four physical substeps.
CONTACT_N = .05
WINDOW = 12
# Eight 40 Hz full-reward steps, 10% of the nominal two-second holding period.
SUCCESS_BONUS = 8.0
FORCE_COST_PER_NS = 0.0


def participation(normal):
    """Saturate each finger and compute simultaneous coverage before temporal pooling."""
    x = np.asarray(normal, dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != 5 or not len(x)
            or not np.isfinite(x).all() or (x < 0).any()):
        raise ValueError("Expected nonnegative normal loads with shape (ticks, 5)")
    c = np.clip(x[-WINDOW:] / CONTACT_N, 0., 1.)
    return float((.5 * c.mean(axis=1) + .5 * c.min(axis=1)).mean())


def normal_impulse(normal, hz):
    """N s, summed over the five fingers and this control step only."""
    loads = np.asarray(normal, dtype=np.float64)
    if (loads.ndim != 2 or loads.shape[1] != 5 or not len(loads) or not np.isfinite(loads).all()
            or (loads < 0.).any() or not np.isfinite(hz) or hz <= 0):
        raise ValueError("Expected nonnegative loads (ticks, 5) and positive sample frequency")
    return float(loads.sum() / hz)


def reward(alive, coverage, *, force_ns, prelift=False, failed=False, succeeded=False):
    """V14. Normal impulse is logged but unpenalized. Only the survival term scales with the fraction of airborne ticks."""
    force_ns = np.asarray(force_ns, dtype=float)
    if not np.isfinite(force_ns).all() or (force_ns < 0.).any():
        raise ValueError("Expected a finite nonnegative normal impulse")
    alive, coverage = (np.asarray(x, dtype=float) for x in (alive, coverage))
    if any(not np.isfinite(x).all() or ((x < 0.) | (x > 1.)).any() for x in (alive, coverage)):
        raise ValueError("Invalid survival fraction or participation")
    if np.any(np.logical_and(succeeded, np.logical_or(prelift, failed))):
        raise ValueError("A successful terminal step must be lifted and free of failures")
    step = np.where(prelift, 0., .6 * alive) + .4 * coverage
    assert FORCE_COST_PER_NS == 0.0
    return np.where(failed, 0., step + SUCCESS_BONUS * np.asarray(succeeded, dtype=bool))


def smooth_max(per_finger, s0):
    """Five non-negative rates in N/s. Log-mean-exp with beta = 1/s0."""
    x = np.asarray(per_finger, dtype=np.float64)
    if x.shape[-1:] != (5,) or np.any(x < 0) or not np.isfinite(x).all():
        raise ValueError("Five non-negative finite rates required")
    if not np.isfinite(s0) or s0 <= 0:
        raise ValueError("s0 must be finite and positive")
    high = x.max(axis=-1)
    scaled = (x - high[..., None]) / s0
    value = high + s0 * np.log(np.exp(scaled).mean(axis=-1))
    return np.maximum(value, 0.)
