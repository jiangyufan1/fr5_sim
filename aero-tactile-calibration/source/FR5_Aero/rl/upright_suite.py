"""V8 fixed schedule for one SAC. Keep v7 validation rows 1–16 unchanged."""
from v5_cases import Case
import numpy as np

KINDS = ('round','box','hex','cup')
FLOOR = .005

def cohort(stage, i):
    if stage == 'train' and 1 <= i <= 256:
        return 'nominal' if (i-1) % 16 < 8 else 'expanded'
    if stage == 'valid' and 1 <= i <= 64:
        return 'v7' if i <= 16 else ('nominal' if i <= 32 else 'expanded')
    raise ValueError((stage, i))

def scene_seed(stage, i):
    """Reserve 128 seeds per case. Stratify by planned force before any rollout."""
    if cohort(stage, i) == 'v7':
        return 71400 + i
    j = i - (1 if stage == 'train' else 17)
    start = (820000 if stage == 'train' else 920000) + 128*j
    # For each shape within each set of eight, one weak and one strong pulse.
    # Swap which one comes first across blocks to balance force and order.
    flip = j//16 if stage == "train" else j//8
    strong = bool((j//4 + (j%4)//2 + flip) % 2)
    for seed in range(start, start+128):
        if (np.random.default_rng(10**6+seed).uniform(.50,1.55) >= 1.) == strong:
            return seed
    raise ValueError('No planned force in stratum')

def case(stage, i):
    kind = KINDS[(i-1)%4]
    seed = scene_seed(stage, i)
    rng = np.random.default_rng(seed)
    expanded = cohort(stage,i) == 'expanded'
    mass = 12. if kind == 'cup' else float(rng.integers(30,61))
    mu = round(float(rng.uniform(.55 if expanded else .62, .75)), 2)
    span = .50 if expanded else .22
    dx,dy = rng.uniform(-span,span,2)
    yaw = float(rng.uniform(-1.,1.)) if expanded else 0.
    return Case(stage, i, seed, kind, mass, mu, round(mu-.1,2),
                0., 0., float(dx), float(dy), yaw, stage='A1')
