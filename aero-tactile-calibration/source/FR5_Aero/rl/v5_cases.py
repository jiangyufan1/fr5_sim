"""Reproducible A1, C and D schedules. Pose errors are actual minus estimated."""

from dataclasses import asdict, dataclass, replace
from operator import index
from random import Random

KINDS = ("box", "round", "hex")


@dataclass(frozen=True)
class Case:
    split: str
    index: int
    seed: int
    kind: str
    mass_g: float
    static_mu: float
    dynamic_mu: float
    start_rad: float
    travel_rad: float
    dx_mm: float
    dy_mm: float
    yaw_deg: float
    stage: str = "A1"
    com_z_mm: float = 0.  # C1 local Z, with total mass held fixed
    force_N: float = 0.  # C2 signed world Y, D2 positive magnitude toward -Z
    delay_ticks: int = 0  # physical ticks after first reaching the 2.25 s lift phase
    duration_ticks: int = 0
    initial_ml: float = 0.
    added_ml: float = 0.

    def record(self):
        return asdict(self)


# Each row is repeated for all three shapes. The checks vary one factor at
# a time. Validation is fixed across policies, checkpoints and training seeds.
# Columns: mass, static friction, j1 start, j1 travel, dx, dy, yaw.
_CHECK = (
    (40., .70, 0., -.15, 0., 0., 0.),
    (40., .70, 0., -.18, 0., 0., 0.),
    (40., .70, 0., -.15, .4, -.4, 0.),
    (40., .70, 0., -.15, 0., 0., 1.),
)
_VALIDATION = (
    (33., .68, -.016, -.155,  .25, -.35,  .75),
    (48., .57,  .006, -.175, -.45,  .25,  .35),
    (57., .73, -.006, -.145, -.25, -.25, -.75),
    (42., .62,  .016, -.165,  .45,  .35, -.35),
)


def _development(split):
    """Six C1 cases, then a pair of opposite C2 pulses per shape."""
    if split == "check":
        poses = (_CHECK[0],) * 3
        offsets = (2., -4., 6.)
        pulse_poses = (_CHECK[2], _CHECK[0], _CHECK[0])
        pulses = ((.20, 48, 48), (.30, 96, 72), (.45, 120, 96))
    else:
        poses = _VALIDATION[:3]
        offsets = (-2.5, 3.5, -5.5)
        pulse_poses = _VALIDATION[1:]
        pulses = ((.35, 84, 84), (.40, 60, 60), (.25, 108, 60))
    for kind, sign in (("box", 1), ("hex", -1)):
        for pose, offset in zip(poses, offsets):
            yield kind, pose, dict(stage="C1", com_z_mm=sign*offset)
    for sign in (1, -1):
        for kind, pose, (force, delay, duration) in zip(KINDS, pulse_poses, pulses):
            yield kind, pose, dict(stage="C2", force_N=sign*force,
                                   delay_ticks=delay, duration_ticks=duration)


def _training(rng):
    """Balance the shape, mass and friction levels in successive blocks."""
    def shuffled(values):
        return rng.sample(values, len(values))

    masses = shuffled((30., 35., 45., 55., 60.))
    friction = shuffled((.55, .60, .65, .70, .75))
    groups = {}
    for j, kind in enumerate(shuffled(KINDS)):
        # One nominal pose and one example per XY quadrant for each shape.
        dx = shuffled((.2, .3, .4, .5))
        dy = shuffled((.2, .3, .4, .5))
        signs = shuffled(((-1, -1), (-1, 1), (1, -1), (1, 1)))
        poses = [(0., -.15, 0., 0., 0.)]
        poses.extend(zip(
            shuffled((-.02, -.01, .01, .02)),
            shuffled((-.14, -.16, -.17, -.18)),
            (d * sx for d, (sx, _) in zip(dx, signs)),
            (d * sy for d, (_, sy) in zip(dy, signs)),
            shuffled((-1., -.5, .5, 1.)),
        ))
        # Different cyclic shifts give each shape all five levels and avoid
        # repeating a mass / friction pair across the first fifteen trials.
        groups[kind] = [
            (masses[(i + j) % 5], friction[(i + 2*j) % 5], *pose)
            for i, pose in enumerate(shuffled(poses))
        ]

    # Each complete block contains all three shapes. The extra case draws
    # the same factors at a distinct mass so it cannot duplicate a prior case.
    previous = None
    for i in range(5):
        order = shuffled(KINDS)
        if order[0] == previous:
            order.reverse()
        for kind in order:
            yield kind, groups[kind][i]
        previous = order[-1]
    kind = rng.choice([k for k in KINDS if k != previous])
    params = rng.choice([p for p in groups[kind] if p[4] != 0.])
    yield kind, (50., *params[1:])


def _assign_loads(rows, rng):
    """Keep the A1 base schedule. Each eight-worker block sees all three stages."""
    pulses = [(.20, 72, 48), (.30, 96, 72), (.45, 120, 96),
              (.40, 48, 72), (.25, 120, 48), (.35, 72, 96)]
    rng.shuffle(pulses)
    signs = rng.sample([1, -1, 1], 3)
    for block in range(2):
        ids = range(8*block, 8*block+8)
        by_kind = {k: [i for i in ids if rows[i].kind == k] for k in KINDS}
        for kind, sign in zip(KINDS, signs):
            choices = by_kind[kind]
            rng.shuffle(choices)
            i = choices.pop()
            force, delay, duration = pulses.pop()
            rows[i] = replace(rows[i], stage="C2", force_N=sign*(1-2*block)*force,
                              delay_ticks=delay, duration_ticks=duration)
        for kind, sign in (("box", 1), ("hex", -1)):
            i = by_kind[kind].pop()
            rows[i] = replace(rows[i], stage="C1", com_z_mm=sign*(2., -4.)[block])
        if block == 0:
            # At least one non-round shape occurs three times in the first 8.
            kind = rng.choice([k for k in ("box", "hex") if by_kind[k]])
            i = by_kind[kind].pop()
            rows[i] = replace(rows[i], stage="C1", com_z_mm=rng.choice([-6., 6.]))
    return rows


# D1: dry cup, water added in mL. D2: downward magnitude in N.
# C2: signed horizontal force in N after the extra 2 s hold.
# Columns: kind, mass g, static friction, amount, delay ticks, duration ticks.
_LOADS = {
    "check": (
        ("cup", 12., .75, 15., 36, 360),
        ("cup", 12., .70, 25., 60, 480),
        ("cup", 12., .66, 35., 84, 552),
        ("cup", 12., .62, 40., 96, 624),
        ("round",   35., .70, .15, 48, 480),
        ("round_s", 40., .72, .25, 72, 576),
        ("round_l", 48., .72, .40, 96, 720),
        ("round",   62., .62, .55, 120, 864),
        ("box",   40., .70,  .50, 1152, 48),
        ("hex",   40., .70, -.65, 1164, 60),
        ("round", 40., .70,  .85, 1190, 86),
        ("round", 40., .70, -.85, 1190, 86),
    ),
    "validation": (
        ("cup", 12., .73, 17., 84, 408),
        ("cup", 12., .67, 24., 48, 444),
        ("cup", 12., .71, 31., 96, 516),
        ("cup", 12., .64, 39., 60, 612),
        ("round_s", 38., .71, .22, 84, 552),
        ("round",   56., .64, .32, 108, 672),
        ("round_l", 46., .69, .43, 60, 792),
        ("round",   60., .66, .52, 96, 828),
        ("round", 44., .67, -.56, 1182, 66),
        ("box",   54., .63,  .68, 1160, 54),
        ("hex",   49., .69, -.77, 1176, 78),
        ("round", 52., .65,  .83, 1168, 84),
    ),
    "train": (
        ("cup", 12., .74, 18., 48, 384),
        ("cup", 12., .68, 28., 72, 456),
        ("cup", 12., .72, 22., 96, 420),
        ("cup", 12., .65, 36., 60, 588),
        ("round_s", 37., .73, .20, 60, 504),
        ("round",   50., .65, .38, 108, 696),
        ("round_l", 43., .70, .29, 84, 624),
        ("round",   58., .63, .48, 72, 816),
        ("box",   45., .68, -.54, 1170, 60),
        ("round", 55., .66,  .72, 1158, 72),
        ("hex",   47., .70, -.80, 1188, 84),
    ),
}

# Base angle, travel, XY estimation errors (mm), yaw error (degrees).
_POSES = {
    "check": ((0., -.15, 0., 0., 0.),)*4,
    "train": ((0., -.15, 0., 0., 0.), (.010, -.16, .2, -.1, .5),
              (-.008, -.155, -.15, .15, -.5), (.006, -.165, .1, .2, -.25)),
    "validation": ((-.006, -.16, .1, -.15, -.35), (.008, -.155, -.2, -.1, .65),
                   (.012, -.145, .15, .1, -.75), (-.010, -.17, -.1, .2, .25)),
}


def _load_plan(split, seed, base):
    plan = []
    for i, (kind, mass, mu, amount, delay, duration) in enumerate(_LOADS[split]):
        stage = ("D1", "D2", "C2")[i//4]
        plan.append(Case(split, i+1, base+i+1, kind, mass, mu, round(mu-.10, 2),
                         *_POSES[split][i%4], stage=stage, delay_ticks=delay,
                         duration_ticks=duration, force_N=0. if stage == "D1" else amount,
                         added_ml=amount if stage == "D1" else 0.))
    if split != "train":
        return plan

    # Replay five actual training conditions, never the older validation cases.
    old = cases("train", seed, stage="C")
    rng = Random(seed)
    a1 = [c for c in old if c.stage == "A1"]
    # Prefer one case per shape, filling any gaps from the remaining A1 pool.
    rng.shuffle(a1)
    review = [next(c for c in a1 if c.kind == k) for k in KINDS
              if any(c.kind == k for c in a1)]
    review += [c for c in a1 if c not in review]
    offsets = [next(c for c in old if c.stage == "C1" and c.kind == k and c.com_z_mm*z > 0)
               for k,z in (("box", 1), ("hex", -1))]
    blocks = [
        [*plan[0:2], *plan[4:6], plan[8], review[0], review[1], offsets[0]],
        [*plan[2:4], *plan[6:8], *plan[9:], review[2], offsets[1]],
    ]
    for block in blocks:
        rng.shuffle(block)
    return [replace(c, index=i, seed=base+i) for i,c in enumerate(blocks[0]+blocks[1], 1)]


def cases(split, seed=2026, stage="A1"):
    """D mixes two load types and stronger side pushes with A1/C1 rehearsal."""
    seed = index(seed)
    if seed < 0:
        raise ValueError("Expected a nonnegative seed")
    if stage not in ("A1", "C", "D"):
        raise ValueError(f"Unknown schedule {stage!r}")
    base = {"train": 100_000 + 100*seed, "smoke": 1000, "check": 2000, "validation": 3000}
    if split not in base:
        raise ValueError(f"Unknown split {split!r}")
    if stage == "D" and split != "smoke":
        return _load_plan(split, seed, base[split])
    if split == "train":
        rng = Random(seed)
        rows = ((k, p, {}) for k, p in _training(rng))
    elif stage == "C" and split != "smoke":
        rows = _development(split)
    else:
        table = {"smoke": _CHECK[:1], "check": _CHECK, "validation": _VALIDATION}[split]
        rows = ((k, p, {}) for p in table for k in KINDS)
    plan = [
        Case(split, i, base[split] + i, kind, mass, mu, round(mu - .10, 2), *pose, **load)
        for i, (kind, (mass, mu, *pose), load) in enumerate(rows, 1)
    ]
    return _assign_loads(plan, rng) if stage == "C" and split == "train" else plan
