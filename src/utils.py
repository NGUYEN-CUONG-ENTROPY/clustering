"""Shared utilities for seeding, W&B experiment tracking, JSON I/O, and IEEE plotting.

Owner: Phạm Trần Anh Quân (MSSV: 24127226)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe publication palette
IEEE_COLORS = {
    "SpectACl": "#D55E00",        # vermilion
    "SpectACl(N)": "#0072B2",     # blue
    "Split-SpectACl": "#009E73",  # bluish green
    "Adaptive-SpectACl": "#CC79A7",  # reddish purple
    "SC": "#56B4E9",              # sky blue
    "RSC": "#E69F00",             # orange
    "DBSCAN": "#4D4D4D",          # dark gray
}


def set_global_seed(seed: int = 42) -> np.random.Generator:
    """Set deterministic seeds for Python's random and NumPy RNGs.

    Parameters
    ----------
    seed : int, default=42
        Integer random seed.

    Returns
    -------
    np.random.Generator
        Seeded NumPy Generator instance.
    """
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file for dataset provenance checks.

    Parameters
    ----------
    path : str or Path
        File path to hash.

    Returns
    -------
    str
        Lowercase 64-character SHA-256 hexadecimal digest.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_ieee_plot_style() -> None:
    """Configure Matplotlib defaults for crisp IEEE double-column vector figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
        }
    )


def save_figure(fig: plt.Figure, out_base: str | Path) -> Tuple[Path, Path]:
    """Save figure as both vector PDF (for IEEE LaTeX) and high-DPI PNG (for notebooks).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    out_base : str or Path
        Output path without extension (or with extension, which will be replaced).

    Returns
    -------
    tuple of (Path, Path)
        Saved (pdf_path, png_path).
    """
    base = Path(out_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = base.with_suffix(".pdf")
    png_path = base.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    return pdf_path, png_path


def save_results_json(data: Any, path: str | Path) -> Path:
    """Serialize experimental results cleanly to JSON, converting NumPy scalars/NaNs.

    Parameters
    ----------
    data : Any
        Nested dictionary or list of results.
    path : str or Path
        Destination JSON path.

    Returns
    -------
    Path
        Path to saved JSON file.
    """

    def _convert(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return _convert(obj.tolist())
        if isinstance(obj, (np.floating, float)):
            val = float(obj)
            return None if np.isnan(val) or np.isinf(val) else val
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        return obj

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_convert(data), f, indent=2, ensure_ascii=False)
    return out_path


def load_results_json(path: str | Path) -> Any:
    """Load previously saved JSON results."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class WandBTracker:
    """Safe Weights & Biases experiment logger with automatic offline fallback.

    Logs configuration, seed, run name, and clustering metrics to a public W&B
    project when authenticated, or safely falls back to offline/disabled mode
    in environments without a W&B API key (e.g., anonymous Molab viewers).

    Parameters
    ----------
    project : str, default="spectacl-clustering-repro"
        W&B project name.
    entity : str or None, default=None
        Optional W&B team/user entity.
    enabled : bool, default=True
        Whether to attempt W&B logging.
    """

    def __init__(
        self,
        project: str = "spectacl-clustering-repro",
        entity: Optional[str] = None,
        enabled: bool = True,
    ) -> None:
        self.project = os.environ.get("WANDB_PROJECT", project)
        self.entity = os.environ.get("WANDB_ENTITY", entity)
        self.enabled = enabled and os.environ.get("WANDB_DISABLED", "false").lower() != "true"

    def log_run(
        self,
        run_name: str,
        config: Dict[str, Any],
        metrics: Dict[str, Any],
        group: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> Optional[str]:
        """Log a single experiment run to W&B and return its run URL/ID if active.

        Parameters
        ----------
        run_name : str
            Human-readable run name matching tables in Report.pdf.
        config : dict
            Hyperparameters, dataset name, seed, and algorithm configuration.
        metrics : dict
            Evaluated clustering metrics (ACC, F1, NMI, ARI, Silhouette, etc.).
        group : str or None, default=None
            W&B run group (e.g., "01_main_experiments").
        tags : list of str or None, default=None
            Optional W&B tags.

        Returns
        -------
        str or None
            W&B run URL or local run ID if logged, else None.
        """
        if not self.enabled:
            return None
        try:
            import wandb

            mode = os.environ.get("WANDB_MODE")
            if mode is None:
                has_key = bool(os.environ.get("WANDB_API_KEY")) or (
                    Path.home() / ".netrc"
                ).exists()
                mode = "online" if has_key else "offline"

            clean_metrics = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float, np.number)) and np.isfinite(float(v))
            }
            run = wandb.init(
                project=self.project,
                entity=self.entity,
                name=run_name,
                group=group,
                tags=tags or [],
                config=config,
                mode=mode,
                reinit="finish_previous",
                settings=wandb.Settings(silent=True),
            )
            wandb.log(clean_metrics)
            for k, v in clean_metrics.items():
                run.summary[k] = v
            run_id = run.url or run.id
            run.finish()
            return run_id
        except Exception as exc:  # logging must never stop an experiment
            warnings.warn(f"W&B logging of run '{run_name}' failed: {exc}", RuntimeWarning)
            return None


def available_ram_gb() -> float:
    """Return the currently available system RAM in GB (psutil).

    Used only to check, before a large run such as the full 60k MNIST epsilon
    graph, that the machine has enough free memory (approved use of psutil).
    """
    import psutil

    return psutil.virtual_memory().available / 1024**3


class MemoryMonitor:
    """Measure wall time and peak resident memory (RSS) of a code block.

    A daemon thread samples the RSS of the current process with psutil every
    ``interval`` seconds; ``peak_mb`` is the largest RSS seen minus the RSS at
    entry, i.e. the extra memory the block needed. Used only for the memory and
    runtime ablation (approved use of psutil), never inside the algorithms.

    Example
    -------
    >>> with MemoryMonitor() as mon:
    ...     W, eps = build_epsilon_graph(X)
    >>> mon.peak_mb, mon.seconds
    """

    def __init__(self, interval: float = 0.02) -> None:
        self.interval = interval
        self.peak_mb = 0.0
        self.seconds = 0.0
        self._stop = threading.Event()

    def _sample(self) -> None:
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss
            if rss > self._peak:
                self._peak = rss
            time.sleep(self.interval)

    def __enter__(self) -> "MemoryMonitor":
        import psutil

        self._proc = psutil.Process()
        self._base = self._proc.memory_info().rss
        self._peak = self._base
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._t0 = time.perf_counter()
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.seconds = time.perf_counter() - self._t0
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._proc.memory_info().rss)
        self.peak_mb = (self._peak - self._base) / 1024**2
