"""Distributed elastic foundation. SI units. Forces act on the pad.

Sensor frame (x,y,z) = distal (+X,-Z,+Y), compression positive. Each
quadrature node stores tangential deflection in the material pad frame.
This is a Winkler model, not an inverse fit to PhysX impulses.
"""
from dataclasses import dataclass
import numpy as np

SIZE = np.array([[.012, .018]] * 4 + [[.016, .022]])
DEFAULT_SUBDIV = 16


@dataclass(frozen=True)
class Material:
    kn: float = 5.e7
    kt: float = 2.e7
    cn: float = 1.4e4
    ct: float = 3500.
    static: float = .9
    dynamic: float = .8

    def __post_init__(self):
        if not (self.kn > 0 and self.kt > 0 and self.cn >= 0 and self.ct >= 0
                and self.static >= self.dynamic >= 0 and np.isfinite(
                    [self.kn,self.kt,self.cn,self.ct,self.static,self.dynamic]).all()):
            raise ValueError("Invalid elastic foundation material")


class Foundation:
    """Uniform composite midpoint quadrature. Optional partial area fractions."""
    def __init__(self, subdivisions=DEFAULT_SUBDIV, material=None):
        if type(subdivisions) is not int or not 1 <= subdivisions <= 128:
            raise ValueError("Invalid integration grid")
        self.s = s = subdivisions
        self.material = material or Material()
        i,j = np.indices((10*s,6*s))
        self.xy = np.stack(((j+.5)/(6*s)-.5, .5-(i+.5)/(10*s)),axis=-1)[None]*SIZE[:,None,None,:]
        self.pitch = SIZE / [6*s,10*s]
        self.area = self.pitch.prod(1)[:,None,None]
        self.shape = self.xy.shape[:-1]
        self.xi = np.zeros_like(self.xy)
        self.sliding = np.zeros(self.shape,bool)
        self.node_N = np.zeros((*self.shape,3))
        self.force_N = np.zeros((5,10,6,3))

    def reset(self):
        self.xi.fill(0)
        self.sliding.fill(False)
        self.node_N.fill(0)
        self.force_N.fill(0)

    def integrate(self, field):
        """Keep all force components signed. No renormalization or smoothing."""
        s = self.s
        return field.reshape(5,10,s,6,s,-1).sum((2,4))

    def step(self, depth, velocity, dt=1/480, fraction=None):
        """Depth into pad; velocity of the indenter relative to the pad.

        A displacement-controlled equilibrium uses one increment followed by
        zero velocity. Partial areas represent cell boundaries, not pressure
        redistribution. The returned tensor is in N, not Pa.
        """
        if not np.isfinite(dt) or dt<=0:
            raise ValueError("Positive finite dt required")
        d = np.broadcast_to(np.asarray(depth,float),self.shape)
        v = np.broadcast_to(np.asarray(velocity,float),self.node_N.shape)
        if not np.isfinite(d).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite contact inputs")
        a = self.area
        if fraction is not None:
            f = np.broadcast_to(fraction,self.shape)
            if not np.isfinite(f).all() or (f<0).any() or (f>1).any():
                raise ValueError("Area fraction must be between zero and one")
            a = a*f
        m = self.material
        p = np.where((d>0)&(a>0),np.maximum(m.kn*d + m.cn*v[...,2],0.),0.)
        live = p>0
        if not live.any():
            self.reset()
            return self.force_N.copy()
        # Work on active sites only. Store elastic deformation, not a force
        # computed from the payload weight or the requested reference.
        self.xi[~live] = 0.
        self.sliding[~live] = False
        self.node_N.fill(0.)
        self.node_N[...,2] = p*a
        vt = v[...,:2][live]
        xi = self.xi[live]+dt*vt
        trial = m.kt*xi + m.ct*vt
        norm = np.linalg.norm(trial,axis=1)
        load = p[live]
        speed = np.linalg.norm(vt,axis=1)
        # Stay on the kinetic branch under continued slip. Stop on unloading
        # or direction reversal, permitting elastic unloading before reversal.
        running = self.sliding[live] & (np.sum(trial*vt,axis=1)>0) & (norm>=m.dynamic*load)
        yield_site = (norm > m.static*load) | running
        if yield_site.any():
            direction = trial[yield_site]/np.maximum(norm[yield_site,None],1.e-30)
            moving = speed[yield_site]>1.e-12
            direction[moving] = vt[yield_site][moving]/speed[yield_site][moving,None]
            limit = m.dynamic*load[yield_site,None]
            trial[yield_site] = limit*direction
            # Project the spring back to the friction disk. Bound the
            # dashpot share so unloading never creates a reversed preload.
            xi[yield_site] = np.maximum(0.,limit-m.ct*speed[yield_site,None])*direction/m.kt
        self.sliding[live] = yield_site
        self.xi[live] = xi
        self.node_N[...,:2][live] = trial*np.broadcast_to(a,self.shape)[live,None]
        self.force_N = self.integrate(self.node_N)
        return self.force_N.copy()

    def moments(self, xy=None):
        """Moment about each pad-face center from subcell forces (N m)."""
        x,y = np.moveaxis(self.xy if xy is None else xy,-1,0)
        a,b,n = np.moveaxis(self.node_N,-1,0)
        return np.stack((y*n,-x*n,x*b-y*a),axis=-1).sum((1,2))

    def cop(self, xy=None):
        m = self.moments(xy)
        z = self.force_N[...,2].sum((1,2))
        return np.divide(np.stack((-m[:,1],m[:,0]),1),z[:,None],
                         out=np.full((5,2),np.nan),where=z[:,None]>0)


def clip_rectangle(grid, center, size):
    """Area and centroid of each site cut by a pad-aligned rectangle.

    Evaluated geometrically before traction. The same routine accepts moving
    punches, one footprint per finger, and unequal widths in SI units.
    """
    center = np.broadcast_to(np.asarray(center,float),(5,2))[:,None,None,:]
    half = np.broadcast_to(np.asarray(size,float),(5,2))[:,None,None,:]/2
    if (half<=0).any() or not np.isfinite(center).all() or not np.isfinite(half).all():
        raise ValueError("Invalid patch")
    pitch = grid.pitch[:,None,None,:]
    low = np.maximum(grid.xy-.5*pitch,center-half)
    high = np.minimum(grid.xy+.5*pitch,center+half)
    frac = np.clip((high-low)/pitch,0.,1.).prod(-1)
    frac[frac<1.e-12] = 0.  # A merely touching edge cannot start a friction spring.
    centroid = np.where(frac[...,None]>0,.5*(high+low),grid.xy)
    return frac,centroid
