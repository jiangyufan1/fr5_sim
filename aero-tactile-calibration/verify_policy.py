"""Check archived V16-B inference against one recorded 550 ms episode on CPU."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from v16b.lower.net import Policy

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'v16b/ckpt/selected.pt'
EXPECTED = 'ecee936743763719b204d8a831f3d559ea27c8f5530986c727c36c14ecf70334'


def main():
    digest = sha256(MODEL.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError(f'Unexpected checkpoint SHA-256: {digest}')
    torch.set_num_threads(1)
    policy = Policy(MODEL)
    with np.load(ROOT / 'v16b/example.npz', allow_pickle=False) as data:
        if str(data['model_sha256']) != digest or data['acted'].shape != (22, 7):
            raise ValueError('Example and model do not match')
        # Load once. Keep the same recurrent state from step 0 through step 21.
        request, goal = data['request'], data['goal']
        inputs = zip(data['obs'], data['obs_tip'], data['obs_cmd'], request, strict=True)
        policy.reset()
        out = np.stack([policy.step(taxel, tip, cmd, goal, float(u))
                        for taxel, tip, cmd, u in inputs])
        if not np.isfinite(out).all() or np.any(np.abs(out) > 1):
            raise ValueError('Non-finite or out-of-range actuator output')
        np.testing.assert_array_equal(out[request == 0], 0.0)
        np.testing.assert_allclose(out, data['acted'], rtol=0, atol=1e-6)
        delta = float(np.abs(out - data['acted']).max())
    print(f'PASS  {len(out)} steps x 7 outputs  max absolute error {delta:.3g}')
    print(f'Checkpoint SHA-256 {digest}')


if __name__ == '__main__':
    main()
