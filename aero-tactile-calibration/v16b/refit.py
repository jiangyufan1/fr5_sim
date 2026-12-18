"""Refit one archived supervised phase in an isolated directory without Isaac or MuJoCo."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import zipfile

HERE = Path(__file__).resolve().parent
FIT_DIGEST = '0167d47d4680eef576472fafcb1bfc65c983d357df67974e9003f13f8e0ef8ad'
INITIAL_DIGEST = '75bdfd93f63049993cf4f4278147b6f44c9c06218b9ad3a6d58636bdf5977dd8'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', type=int, choices=(1, 2))
    parser.add_argument('--output', type=Path, help='New directory. Default: v16b/refit-phase{1,2}')
    args = parser.parse_args()
    directory = (args.output or HERE / f'refit-phase{args.phase}').resolve()
    archive = HERE / 'fit_inputs.zip'
    initial = HERE / 'ckpt/initial.pt'
    for src, digest in ((archive, FIT_DIGEST), (initial, INITIAL_DIGEST)):
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected checksum: {src}')
    sys.path.insert(0, str(HERE / 'lower'))
    import fit
    if not fit.torch.cuda.is_available():
        raise RuntimeError('The archived training loop requires PyTorch with CUDA.')
    directory.mkdir(parents=True, exist_ok=False)
    ckpt = directory / 'ckpt'
    ckpt.mkdir()
    (directory / 'lower').mkdir()
    shutil.copyfile(HERE / 'lower/net.py', directory / 'lower/net.py')
    if args.phase == 2:
        # The aggregate labels were collected under this exact phase-one policy.
        shutil.copyfile(initial, ckpt / 'initial.pt')
    with zipfile.ZipFile(archive) as dataset:
        for stage, tag, n in [('train', 'demo', 24), ('dev', 'demo', 8), ('aggregate', 'policy', 16)]:
            if stage == 'aggregate' and args.phase == 1:
                continue
            (directory / stage).mkdir()
            for i in range(1, n+1):
                rel = f'{stage}/{i:02}_{tag}.npz'
                (directory / rel).write_bytes(dataset.read(rel))
    fit.D = directory
    fit.P = ckpt
    fit.run(args.phase)


if __name__ == '__main__':
    main()
