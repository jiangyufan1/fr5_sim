"""Shared environment launcher. Switches are intentionally distinct from Kit arguments."""

from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[4]
RUNS = ROOT / "runs" / "aero_sac"


def launch(parser, fn):
    parser.add_argument("--show", action="store_true", help="Display the simulator window")
    launch_parsed(parser.parse_args(), fn)


def launch_parsed(args, fn):
    from isaaclab.app import AppLauncher

    # The CPU PhysX contact callback preserves collision-shape identities.
    app = AppLauncher(headless=not args.show, device="cpu")
    try:
        import torch

        torch.set_num_threads(1)
        fn(args)
    except BaseException as exc:
        # Kit shutdown can mask failures by exiting with status 0.
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
    finally:
        from isaaclab.sim import SimulationContext

        SimulationContext.clear_instance()
        app.app.close(wait_for_replicator=False, skip_cleanup=False)
