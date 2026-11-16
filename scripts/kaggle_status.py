"""Show the Kaggle status of launched runs (from results/kaggle/manifest.json).

Examples:
    python scripts/kaggle_status.py                       # all runs
    python scripts/kaggle_status.py --sweep baseline      # one sweep
    python scripts/kaggle_status.py --watch 300           # re-poll every 5 min until all finish
    python scripts/kaggle_status.py --smoke               # print the manifest only, no API calls

Statuses come from ``kaggle kernels status``: queued, running, complete, error,
cancelRequested/cancelAcknowledged. ``error`` usually means the kernel crashed or hit the
12 h limit: fetch it, check ``status.json``, and relaunch with ``kaggle_launch.py --resume``.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

from swarm_robust.utils import kaggle_tools as kt

TERMINAL = {"complete", "error", "cancelacknowledged", "cancelrequested"}


@dataclass
class StatusConfig:
    sweep: str | None = None
    only: list[str] | None = None
    watch: int = 0  # seconds between polls; 0 = poll once
    smoke: bool = False


def parse_args(argv: list[str] | None = None) -> StatusConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", help="only runs of this sweep (the YAML's `sweep:` name)")
    p.add_argument("--only", nargs="+", help="only these run names, e.g. baseline_pybullet_n2_none_s0")
    p.add_argument("--watch", type=int, default=0, help="re-poll every N seconds until all are finished")
    p.add_argument("--smoke", action="store_true", help="list manifest entries without calling Kaggle")
    return StatusConfig(**vars(p.parse_args(argv)))


def selected(manifest: dict, cfg: StatusConfig) -> dict[str, dict]:
    return {n: e for n, e in manifest["runs"].items()
            if (cfg.sweep is None or e["sweep"] == cfg.sweep) and (cfg.only is None or n in cfg.only)}


def poll(cfg: StatusConfig) -> bool:
    """Print one status table; returns True when every selected run is finished."""
    manifest = kt.load_manifest()
    runs = selected(manifest, cfg)
    if not runs:
        print("no launched runs match (see results/kaggle/manifest.json)")
        return True
    print(f"{'run':40s} {'status':20s} kernel")
    for name, e in sorted(runs.items()):
        if not cfg.smoke:
            status, raw = kt.kernel_status(e["kernel_id"])
            if status == "unknown":
                print(f"    could not parse: {raw}")
            e["last_status"], e["status_at"] = status, kt.now()
        print(f"{name:40s} {e.get('last_status', '?'):20s} https://www.kaggle.com/code/{e['kernel_id']}")
    if not cfg.smoke:
        kt.save_manifest(manifest)
    return all(e.get("last_status") in TERMINAL for e in runs.values())


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    while True:
        done = poll(cfg)
        if done or cfg.watch <= 0 or cfg.smoke:
            return 0
        print(f"[{kt.now()}] next poll in {cfg.watch} s (Ctrl+C to stop)\n")
        time.sleep(cfg.watch)


if __name__ == "__main__":
    sys.exit(main())
