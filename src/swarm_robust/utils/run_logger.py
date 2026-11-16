"""Metrics logging to Weights & Biases plus an always-on local CSV.

W&B mode ``auto``: online if ``WANDB_API_KEY`` is set, otherwise offline (sync later with
``wandb sync <run_dir>/wandb/offline-run-*``). ``disabled`` skips W&B entirely (tests).
The CSV (``<run_dir>/progress.csv``) is the source for figures, so results never depend
on W&B being reachable from Kaggle.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any


class RunLogger:
    def __init__(
        self,
        run_dir: str | Path,
        config: dict[str, Any],
        mode: str = "auto",
        project: str = "swarm-robust",
        run_name: str | None = None,
        resume_id: str | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "progress.csv"
        self._fields: list[str] | None = None
        if self.csv_path.exists():
            with self.csv_path.open() as f:
                self._fields = next(csv.reader(f), None)
        self.wandb_run = None
        if mode == "auto":
            mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
        self.mode = mode
        if mode != "disabled":
            import wandb

            self.wandb_run = wandb.init(
                project=project,
                name=run_name,
                config=config,
                dir=str(self.run_dir),
                mode=mode,
                id=resume_id,
                resume="allow" if resume_id else None,
            )

    @property
    def run_id(self) -> str | None:
        return self.wandb_run.id if self.wandb_run is not None else None

    def log(self, metrics: dict[str, Any], step: int) -> None:
        row = {"global_step": step, **{k: v for k, v in metrics.items() if v is not None}}
        if self.wandb_run is not None:
            self.wandb_run.log(row, step=step)
        new = [k for k in row if k not in (self._fields or [])]
        if self._fields is None or new:
            self._rewrite_with_fields((self._fields or []) + new)
        with self.csv_path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self._fields])

    def _rewrite_with_fields(self, fields: list[str]) -> None:
        """Widen the CSV header when new metric keys appear (e.g. first finished episode)."""
        old: list[dict[str, str]] = []
        if self.csv_path.exists() and self._fields:
            with self.csv_path.open(newline="") as f:
                old = list(csv.DictReader(f))
        with self.csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(old)
        self._fields = fields

    def close(self) -> None:
        if self.wandb_run is not None:
            self.wandb_run.finish()
