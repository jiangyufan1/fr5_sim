"""V15 deterministic load schedules. No Isaac or policy imports.

Ticks count from the first closure command. A ramp [a,b,m] starts at
the previous mass at tick a and reaches m at tick b (inclusive).
"""
import numpy as np
from upright_suite import KINDS, case
from v5_cases import Case

END = 2040
LIFTED = 1080
RING_M = .020
DRY_G = 12.
PROFILES = ('up', 'down', 'up_down', 'down_up', 'irregular_up',
            'irregular_down', 'constant', 'constant')


def _pulses(c):
    # Same RNG order as grip_task.pulses; checked against it by the rig.
    rng = np.random.default_rng(10**6 + c.seed)
    down, up = -float(rng.uniform(.50, 1.55)), float(rng.uniform(.40, 1.55))
    z = [down, up] if ((c.index-1)//4+c.index)%2 else [up, down]
    onsets = [int(rng.integers(1176, 1261)), int(rng.integers(1572, 1669))]
    return [[a, a+int(rng.integers(96, 205)), b] for a,b in zip(onsets,z)]


def _pulse_case(c):
    return c, dict(profile='pulse', dynamic=False, pulses=_pulses(c),
                   mass_g=c.mass_g, ramps=[], transport_rad=0.)


def scenario(split, i):
    n = {'train':256, 'valid':64, 'dev':16, 'load':32, 'constant':32}
    if split not in n or not 1 <= i <= n[split]:
        raise ValueError((split, i))
    batch, slot = divmod(i-1, 16)
    if split == 'valid' or (split == 'train' and slot < 8):
        return _pulse_case(case(split, i))
    seed = dict(train=1510000, dev=1520000, load=1530000, constant=1530000)[split]+i
    rng = np.random.default_rng(seed)
    kind = KINDS[(i-1)%4]
    low = float(rng.integers(12,31) if kind=='cup' else rng.integers(30,51))
    high = low + float(rng.integers(50,86))
    dev_pulse = split == 'dev' and slot < 8
    if split == 'train':
        # Every profile sees all four shapes equally over sixteen batches.
        j = (slot-8+batch)%8
        name = PROFILES[j]
        rising = j%2==0
    else:
        rising = ((i-1)//4)%2==0
        name = 'up_down' if rising else 'down_up'
    initial, other = (low, high) if rising else (high, low)
    if dev_pulse:
        initial = DRY_G if kind=='cup' else float(rng.integers(30,61))
    nominal = dev_pulse and slot<4
    mu = round(float(rng.uniform(.62 if nominal else .55,.75)), 2)
    span = .22 if nominal else .50
    dx, dy = rng.uniform(-span,span,2)
    yaw = 0. if nominal else float(rng.uniform(-1.,1.))
    c = Case(split,i,seed,kind,initial,mu,round(mu-.1,2),0.,0.,float(dx),float(dy),yaw)
    if dev_pulse:
        return _pulse_case(c)
    # Leave the baseline and plateaux long enough for settled-force windows.
    a = int(rng.integers(1212,1297))
    b = a + int(rng.integers(84,169))
    d = int(rng.integers(1620,1705))
    e = d + int(rng.integers(84,169))
    if split == 'constant' or name == 'constant':
        name = 'constant'
        ramps = [[a,b,initial],[d,e,initial]]
    elif name in ('up','down'):
        start = int(rng.integers(1212,1561))
        ramps = [[start,start+int(rng.integers(84,301)),other]]
    elif name.startswith('irregular'):
        mid = initial + float(rng.uniform(.18,.68))*(other-initial)
        ramps = [[a,b,other],[b+36,d-36,mid],[d,e,other]]
    else:
        ramps = [[a,b,other],[d,e,initial]]
    travel = 0.
    if split=='train' and (slot-8)//2==batch%4:
        travel = .012 if slot%2==0 else -.012
    return c, dict(profile=name,dynamic=True,pulses=[],mass_g=initial,
                   ramps=ramps,transport_rad=travel)


def mass_series(plan, ticks=END):
    g = np.full(ticks, plan['mass_g'], dtype=np.float64)
    last = 0
    previous = plan['mass_g']
    for a,b,m in plan['ramps']:
        if not (last<=a<b<END and m>0):
            raise ValueError(plan)
        x = np.clip((np.arange(ticks)-a)/(b-a),0.,1.)
        g += (m-previous)*x**3*(10.-15.*x+6.*x*x)
        g[b:] = m
        previous,last = m,b
    if not (np.isfinite(g).all() and (g>0.).all()):
        raise ValueError(plan)
    return g


def tensor_at(kind, g, reference_g, reference_tensor):
    """SI inertia about the fixed body COM. Added mass is comoving.

    Solids vary density uniformly. Cup ballast is a thin, bonded ring in
    the YZ midplane, inside the cup wall; no liquid dynamics or extra mg.
    """
    if kind=='cup':
        if reference_g!=DRY_G or g<DRY_G:
            raise ValueError((reference_g,g))
        return reference_tensor + (g-DRY_G)*.001*RING_M**2*np.diag([1.,.5,.5])
    return reference_tensor*(g/reference_g)
