"""Two-way coupling of the pad foundation and the CPU PhysX bodies.

Never add a native contact impulse to the same pad/target pair. Keep the
original contact reporter alive for support, non-pad and duplicate checks.
No dependency on training, reward, policy, or an external load reference.
"""
from itertools import product
import numpy as np
from foundation import Foundation, Material
from foundation_world import ConvexPadContact, wrenches
from planar_tactile import PlanarArray
from upright import PlanarTableArray


def targets(env):
    """Match the loaded solid geometries, including the separate cup pieces."""
    if env.bench is None:
        half = .5*np.array(env.case["size_m"])
        return {"/World/Box": [half*np.array(list(product([-1,1],repeat=3)))]}
    if getattr(env.bench, "kind", None) == "paper_cup":
        from cup_model import CUP, solids
        return {CUP: [v for _,v in solids()]}
    from upright_shapes import mesh
    from upright import SIZES
    items={"/World/Item_"+k: [mesh(k,*SIZES[k])[0]] for k in env.bench.items if k!="cup"}
    if "cup" in env.bench.items:
        from cup_model import CUP, solids
        from shell_query import sidewall
        items[CUP]=sidewall()
    return items


class _Exchange:
    """Mixed into the planar reader so TableSupport and outside-pad checks stay active."""
    def prepare(self,env,geometry=None):
        self.layer = Foundation()
        self.geometries = targets(env) if geometry is None else geometry
        self.native_steps = 0
        self.last_wrenches = None
        self.enabled = False

    def install(self,stage):
        from pxr import Sdf, Usd, UsdPhysics, PhysicsSchemaTools
        super().install(stage)
        self.bodies = {}
        exclude=[]
        for path,pieces in self.geometries.items():
            root = stage.GetPrimAtPath(path)
            colliders = [p.GetPath() for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]
            if not colliders:
                raise ValueError("No payload colliders on "+path)
            exclude.extend(colliders)
            key = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
            self.bodies[key] = [ConvexPadContact(vertices) for vertices in pieces]
        for link in self._parents:
            pad = stage.GetPrimAtPath(link+"/cell_0")
            rel = UsdPhysics.FilteredPairsAPI.Apply(pad).CreateFilteredPairsRel()
            rel.SetTargets(exclude)
            if set(rel.GetTargets())!=set(exclude):
                raise RuntimeError("Pad filtering failed")
        self.filter_count=len(exclude)*5

    def begin(self,mu_s,mu_d):
        self.layer.reset()
        from settings_shell import K_SCALE,C_SCALE
        self.nonpad_trace=[]
        self.micro_tick=-1
        self.layer.material=Material(kn=5.e7*K_SCALE,kt=2.e7*K_SCALE,cn=1.4e4*C_SCALE,ct=3500.*C_SCALE,
                                     static=float(mu_s),dynamic=float(mu_d))
        from surface_foundation import FastFoundation
        self.fast=FastFoundation(self.bodies[self._payload],self.layer.material)
        self.previous=None
        self.peak_depth=0.
        self.enabled = True
        self.native_steps = 0
        self.last_wrenches = None

    def exchange(self,env):
        """Sample at the beginning of the physical interval and apply both sides."""
        if not self.enabled:
            return
        self.micro_tick+=1
        robot,box = env.robot,env.box
        finger_ids = env.links[1:]
        tip = robot.data.body_link_state_w[0,finger_ids].numpy().astype(float)
        com = robot.data.body_com_pos_w[0,finger_ids].numpy().astype(float)
        obj = box.data.root_link_state_w[0].numpy().astype(float)
        obj_com = box.data.root_com_pos_w[0].numpy().astype(float)
        # Pose delta on BOTH sides, as in the verified whole-hand calibration.
        from scipy.spatial.transform import Rotation
        cur=np.vstack([tip,obj])
        x=cur.copy()
        if self.previous is not None:
            rot=lambda a: Rotation.from_quat(a[:,[4,5,6,3]])
            x[:,7:10]=(cur[:,:3]-self.previous[:,:3])/self.dt
            x[:,10:]=(rot(cur)*rot(self.previous).inv()).as_rotvec()/self.dt
        self.previous=cur
        tip,obj=x[:-1],x[-1]
        measured,self.max_depth,F,M,f,m=self.fast.step(tip,obj,com,obj_com,self.dt)
        self.peak_depth=max(self.max_depth,self.peak_depth)
        self.layer.force_N=measured
        if self.max_depth<=0:
            self.last_wrenches=None
            return
        self.last_wrenches = (F,M,f,m,com,obj_com)
        x = env.target.new_zeros((len(robot.body_names),3))
        y = env.target.new_zeros(x.shape)
        x[finger_ids]=env.target.new_tensor(F)
        y[finger_ids]=env.target.new_tensor(M)
        robot.root_physx_view.apply_forces_and_torques_at_position(
            force_data=x, torque_data=y, position_data=None, indices=env.ix, is_global=True)
        box.root_physx_view.apply_forces_and_torques_at_position(
            force_data=env.target.new_tensor(f[None]),torque_data=env.target.new_tensor(m[None]),
            position_data=None, indices=env.ix, is_global=True)

    def read(self,tip_pose):
        raw,bad=super().read(tip_pose)
        if np.max(np.abs(raw))>1e-7:
            self.native_steps+=1
            raise RuntimeError("Duplicate native pad response while foundation active")
        self.normal_N[...,2]=self.layer.force_N[...,2]
        self.friction_N[...,:2]=self.layer.force_N[...,:2]
        return self.layer.force_N.copy(), bad


class FoundationArray(_Exchange,PlanarArray):
    pass


class FoundationTableArray(_Exchange,PlanarTableArray):
    pass
