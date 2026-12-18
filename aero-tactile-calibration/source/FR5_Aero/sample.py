"""Offline sampling of public cable routes, no dynamics stepping."""

import json
from pathlib import Path
import mujoco as mj
import numpy as np
from tendon import Transmission, ROOT, MID, END, LINE
from settings import HAND_JOINTS, PAIRS

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source/tetheria/right_hand.xml"


def sample():
    m = mj.MjModel.from_xml_path(str(SOURCE))
    d = mj.MjData(m)
    assert [m.joint(i).name for i in range(m.njnt)] == list(HAND_JOINTS)
    assert m.nu == 7 and m.ntendon == 20
    assert list(zip(m.eq_obj1id, m.eq_obj2id)) == list(PAIRS)
    assert np.all(m.jnt_range[:, 0] == 0)
    assert np.array_equal(m.actuator_trnid[:, 0], [0, 4, 8, 12, 12, 16, 17])
    upper = m.jnt_range[:, 1]
    idx = np.column_stack([ROOT, MID, END])[:, None, :]
    line = np.arange(20).reshape(5, 4, 1)

    def read():
        mj.mj_fwdPosition(m, d)
        return np.concatenate((d.ten_length.reshape(5, 4, 1), d.ten_J[line, idx]), axis=2)

    zero = read()
    initial = d.actuator_length.copy()
    n = 128
    base = np.empty((n + 1, 5, 4, 4))
    distal = np.empty((n + 1, n + 1, 5, 4, 4))
    for i, t in enumerate(np.linspace(0.0, 1.0, n + 1)):
        d.qpos[:] = 0
        d.qpos[ROOT] = t * upper[ROOT]
        base[i] = read()
        d.qpos[ROOT] = 0
        d.qpos[MID] = t * upper[MID]
        for j, w in enumerate(np.linspace(0.0, 1.0, n + 1)):
            d.qpos[END] = w * upper[END]
            distal[i, j] = read() - zero
    np.savez_compressed(
        HERE / "routing.npz",
        joints=HAND_JOINTS,
        upper=upper,
        base=base,
        distal=distal,
        initial=initial,
        limits=m.actuator_ctrlrange,
        k=m.tendon_stiffness,
        rest=m.tendon_lengthspring[:, 0],
        kp=m.actuator_gainprm[:, 0],
        friction=m.dof_frictionloss,
    )
    tr = Transmission()
    errors = []
    for q in np.random.default_rng(42).uniform(size=(1000, 16)) * upper:
        d.qpos[:] = q
        obs = read()
        length, J = tr.evaluate(q)
        err = abs(obs[:, :, 0].ravel() - length)
        errors.append([max(err[LINE]), np.max(abs(obs[:, :, 1:] - J))])
    metrics = dict(
        n=1000,
        seed=42,
        grid_intervals=n,
        max_cable_length_error_m=max(e[0] for e in errors),
        max_jacobian_error_m_per_rad=max(e[1] for e in errors),
        mean_max_cable_length_error_m=float(np.mean(errors, axis=0)[0]),
    )
    (HERE / "routing_check.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(initial, metrics)


if __name__ == "__main__":
    sample()
