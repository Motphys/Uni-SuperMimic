# Adapted from UniLab (Apache-2.0) unilab/rl/logging/offpolicy.py
"""The reference training sink: a Rich live panel, TensorBoard scalars and ``train_log.csv``."""

from __future__ import annotations

import csv
import os
import platform
import re
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import torch
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

from unisupermimic.config import RunConfig
from unisupermimic.training.learner import COLLECT_STAT_NAMES, METRIC_NAMES
from unisupermimic.training.sink import IterationReport

TRAIN_LOG_NAME = "train_log.csv"
_LOG_FIELDS = (
    "iteration",
    "wall_h",
    "sim_steps",
    *METRIC_NAMES,
    *COLLECT_STAT_NAMES,
    "it_per_s",
    "lr",
)
_METRIC_LABELS = (
    ("wm_loss", "wm_loss"),
    ("wm_err8", "wm_err8"),
    ("pi_loss", "pi_loss"),
    ("v_loss", "v_loss"),
    ("imag_rew", "imag_rew"),
    ("imag_survival", "imag_survival"),
    ("pi_gradnorm", "pi_gradnorm"),
    ("lr", "lr"),
)

_SPARKLINE_TICKS = "▁▂▃▄▅▆▇█"
_SPARKLINE_ASCII_TICKS = " .:-=+*#%@"
_RATE_WINDOW = 50

_PHASE_PREFILL = "prefill"
_PHASE_WM = "wm"
_PHASE_JOINT = "joint"
_PHASE_LABELS = {_PHASE_WM: "WM-only", _PHASE_JOINT: "Joint"}


def _cpu_model() -> str:
    """The CPU model: ``/proc/cpuinfo`` on Linux, ``sysctl`` on macOS, else what ``platform`` knows."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            match = re.search(r"^model name\s*:\s*(.+)$", handle.read(), re.MULTILINE)
        if match:
            return match.group(1).strip()
    except OSError:
        pass
    if platform.system() == "Darwin":
        try:
            model = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            model = ""
        if model.strip():
            return model.strip()
    return platform.processor() or "unknown"


def _gpu_names() -> list[str]:
    """The CUDA (or ROCm) devices torch sees, with their memory, and Apple's MPS when it is there."""
    names = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        names.append(f"{properties.name} ({properties.total_memory / (1 << 30):.0f} GB)")
    if torch.backends.mps.is_available():
        names.append("Apple MPS")
    return names


def _memory_total() -> str:
    """The installed memory from ``/proc/meminfo``, or ``unknown`` elsewhere."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            match = re.search(r"^MemTotal:\s*(\d+)\s*kB", handle.read(), re.MULTILINE)
        if match:
            return f"{int(match.group(1)) / (1 << 20):.0f} GB"
    except OSError:
        pass
    return "unknown"


def _device_info_line() -> str:
    """One line with the CPU, the GPUs torch sees and the memory, or an empty line."""
    try:
        gpus = _gpu_names() or ["none"]
        return (
            f"CPU: {_cpu_model()} ({os.cpu_count() or 'unknown'} cores) | "
            f"GPU: {', '.join(gpus)} | Memory: {_memory_total()}"
        )
    except Exception:
        return ""


def _fmt_time(seconds: float) -> str:
    """Seconds as ``45s``, ``12m05s`` or ``1h02m03s``."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _fmt_number(value: float) -> str:
    """A compact fixed-point or scientific rendering."""
    if abs(value) == 0:
        return "0"
    if abs(value) >= 1e6:
        return f"{value:.2e}"
    if abs(value) >= 100:
        return f"{value:.1f}"
    if abs(value) >= 1:
        return f"{value:.3f}"
    if abs(value) >= 0.001:
        return f"{value:.4f}"
    return f"{value:.2e}"


def _console_supports_unicode() -> bool:
    """Whether stdout's encoding takes the panel's symbols."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "⏱ ▲ ▼ ━ ▁█".encode(encoding)
    except UnicodeEncodeError:
        return False
    return True


def _tb_proto_modules() -> tuple[Any, Any]:
    """Import tensorboard's protobuf modules as ``Any``.

    The generated modules define their messages through reflection, which
    static checkers cannot see; returning them as ``Any`` keeps attribute
    access clean without per-line suppressions.
    """
    from tensorboard.compat.proto import event_pb2, summary_pb2

    return event_pb2, summary_pb2


class SuperMimicLogger:
    """A :class:`~unisupermimic.TrainingSink` with a Rich live panel, TensorBoard scalars and a CSV log.

    ``log_dir`` receives ``train_log.csv`` (one row per ``RunConfig.log_every``
    iterations, the same aggregates the panel shows) and, with
    ``tensorboard=True``, a TensorBoard event file with one point per
    iteration. ``console=False`` prints nothing.
    """

    def __init__(
        self,
        *,
        env_name: str,
        num_envs: int,
        log_dir: str | Path,
        backend: str = "",
        console: bool = True,
        tensorboard: bool = True,
        refresh_per_second: int = 1,
    ) -> None:
        """Prepare the panel and, unless disabled, the TensorBoard writer."""
        self.algo_name = "SuperMimic"
        self.env_name = env_name
        self.backend = backend
        self.num_envs = num_envs
        self.log_dir = Path(log_dir)
        self.max_iterations = 0
        self.wm_only_iterations = 0
        self._device_info = _device_info_line()

        self._no_print = not console
        self._unicode_console = _console_supports_unicode()
        self._console = Console(force_terminal=False if not self._unicode_console else None)
        self._interactive = self._console.is_terminal and not self._no_print
        self._refresh_rate = refresh_per_second
        self._live: Live | None = None
        self._last_live_refresh_time: float | None = None

        self._start_time = 0.0
        self._iteration = 0
        self._status = ""
        self._phase = _PHASE_PREFILL
        self._metrics: dict[str, float | None] = {key: None for key, _ in _METRIC_LABELS}
        self._reward_history: deque[float] = deque(maxlen=200)
        self._ep_len: float | None = None
        self._ep_ret_norm: float | None = None
        self._term_frac: float | None = None
        self._exam_survival: float | None = None
        self._exam_fail_ema: float | None = None
        self._collect_time = 0.0
        self._learn_time = 0.0
        self._iteration_time = 0.0
        self._iteration_times: deque[float] = deque(maxlen=_RATE_WINDOW)
        self._iteration_steps: deque[int] = deque(maxlen=_RATE_WINDOW)
        self._phase_times: dict[str, deque[float]] = {
            _PHASE_WM: deque(maxlen=_RATE_WINDOW),
            _PHASE_JOINT: deque(maxlen=_RATE_WINDOW),
        }
        self._last_save = ""

        # One bar per training phase, each with its own ETA: the WM-only and
        # joint phases have very different per-iteration costs, so a single
        # shared bar/ETA is misleading. Buffer prefill stays a status line.
        self._progress = Progress(
            TextColumn("[yellow]{task.description} {task.completed}/{task.total}"),
            BarColumn(bar_width=None),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("[magenta]{task.fields[eta]}"),
            expand=True,
        )
        self._wm_task = None
        self._joint_task = None

        self._tb_writer: Any | None = None
        self._csv_file: Any = None
        self._csv_writer: Any = None
        self._finished = False
        self._closed = False
        if tensorboard:
            self._init_tensorboard()

    def _init_tensorboard(self) -> None:
        """Open the TensorBoard writer (a note when tensorboard is missing)."""
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            if not self._no_print:
                self._console.print("[yellow]tensorboard not installed[/]")
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._tb_writer = SummaryWriter(log_dir=str(self.log_dir))
        if not self._no_print:
            self._console.print(f"[dim]TensorBoard logging to: {self.log_dir}[/]")

    def start(
        self, run: RunConfig, *, num_envs: int, start_iteration: int, wm_only_iterations: int
    ) -> None:
        """Set the run's shape, open ``train_log.csv`` and show the panel."""
        self.num_envs = num_envs
        self.max_iterations = run.iterations
        self.wm_only_iterations = min(max(int(wm_only_iterations), 0), run.iterations)
        wm_total = self.wm_only_iterations
        joint_total = run.iterations - wm_total
        self._wm_task = (
            self._progress.add_task(
                _PHASE_LABELS[_PHASE_WM],
                total=wm_total,
                completed=min(start_iteration, wm_total),
                eta="",
            )
            if wm_total > 0
            else None
        )
        self._joint_task = (
            self._progress.add_task(
                _PHASE_LABELS[_PHASE_JOINT],
                total=joint_total,
                completed=max(start_iteration - wm_total, 0),
                eta="",
            )
            if joint_total > 0
            else None
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / TRAIN_LOG_NAME
        # Line-buffered text writes keep the tail of the log readable while a run is active.
        self._csv_file = log_path.open("a", encoding="utf-8", newline="")
        # ``\n`` rows like every other CSV of this repository (csv's default is ``\r\n``).
        self._csv_writer = csv.writer(self._csv_file, lineterminator="\n")
        if log_path.stat().st_size == 0:
            self._csv_writer.writerow(_LOG_FIELDS)
            self._csv_file.flush()
        self._start_time = time.time()
        if self._no_print:
            return
        if self._interactive:
            self._live = Live(
                self._build_display(),
                console=self._console,
                auto_refresh=False,
                transient=False,
            )
            self._live.start(refresh=True)
        elif self._device_info:
            self._console.print(self._device_info, style="dim")

    def on_status(self, status: str) -> None:
        """Show a status line."""
        self._status = status
        if self._no_print:
            return
        if not self._interactive:
            self._console.print(status, style="dim")
        self._refresh()

    def on_warmup_done(self) -> None:
        """Restart the measured training window after the warm-up collection."""
        self._start_time = time.time()

    def on_checkpoint(self, path: Path) -> None:
        """Remember and show the latest checkpoint."""
        self._last_save = str(path)
        self.on_status(f"Saved checkpoint: {path}")

    def on_iteration(self, report: IterationReport) -> None:
        """Update the panel, write the TensorBoard scalars and the period's CSV row."""
        self._iteration = report.iteration
        policy = report.metrics if report.policy_updated else {}
        self._metrics["wm_loss"] = report.metrics["wm_loss"]
        self._metrics["wm_err8"] = report.metrics["wm_err8"]
        self._metrics["lr"] = report.learning_rate
        for key in ("pi_loss", "v_loss", "imag_rew", "imag_survival", "pi_gradnorm"):
            if key in policy:
                self._metrics[key] = policy[key]
        sim_rew = report.collect.get("sim_rew")
        if sim_rew is not None:
            self._reward_history.append(sim_rew)
        for key, attribute in (
            ("ep_len", "_ep_len"),
            ("ep_ret_norm", "_ep_ret_norm"),
            ("term_frac", "_term_frac"),
        ):
            value = report.collect.get(key)
            if value is not None:
                setattr(self, attribute, value)
        self._exam_survival = report.collect.get("exam_survival")
        self._exam_fail_ema = report.exam_fail_ema
        self._collect_time = report.collect_time
        self._learn_time = report.learn_time
        self._iteration_time = report.iteration_time
        # ``iteration`` is the 1-based completed count; the 0-based loop counter
        # enters the joint phase at the world-model-only boundary.
        phase = _PHASE_JOINT if report.iteration > self.wm_only_iterations else _PHASE_WM
        self._phase = phase
        if report.iteration_time > 0:
            self._iteration_times.append(report.iteration_time)
            self._iteration_steps.append(report.collect_steps * self.num_envs)
            self._phase_times[phase].append(report.iteration_time)
        self._status = _PHASE_LABELS[phase]
        if self._wm_task is not None:
            self._progress.update(
                self._wm_task,
                completed=min(report.iteration, self.wm_only_iterations),
                eta=self._phase_eta(_PHASE_WM),
            )
        if self._joint_task is not None:
            self._progress.update(
                self._joint_task,
                completed=max(report.iteration - self.wm_only_iterations, 0),
                eta=self._phase_eta(_PHASE_JOINT),
            )

        scalars: dict[str, float] = {
            "Loss/world_model": report.metrics["wm_loss"],
            "Loss/world_model_err8": report.metrics["wm_err8"],
            "Train/learning_rate": report.learning_rate,
            "Perf/iteration_time": report.iteration_time,
            "Perf/collect_time": report.collect_time,
            "Perf/learning_time": report.learn_time,
            "Perf/it_per_s": self._it_per_s,
            "Perf/sim_steps_per_s": self._sim_steps_per_s,
        }
        if "pi_loss" in policy:
            scalars["Loss/policy"] = policy["pi_loss"]
            scalars["Loss/value"] = policy["v_loss"]
            scalars["Loss/imagined_reward"] = policy["imag_rew"]
            scalars["Train/grad_norm"] = policy["pi_gradnorm"]
        if "imag_survival" in policy:
            scalars["Loss/imagined_survival"] = policy["imag_survival"]
        for name, value in policy.items():
            if name not in METRIC_NAMES:
                scalars[f"Auxiliary/{name}"] = value
        if sim_rew is not None:
            scalars["Reward/sim_step_norm"] = sim_rew
        for key, tag in (
            ("ep_len", "Episode/length"),
            ("ep_ret_norm", "Episode/return_norm"),
            ("term_frac", "Episode/terminated_frac"),
        ):
            if key in report.collect and report.collect[key] is not None:
                scalars[tag] = report.collect[key]  # type: ignore[assignment]
        if self._exam_survival is not None:
            scalars["Exam/survival"] = self._exam_survival
        if self._exam_fail_ema is not None:
            scalars["Exam/margin_fail_ema"] = self._exam_fail_ema
        self._write_tb_scalars(list(scalars.items()), report.iteration)
        if report.period is not None and self._csv_writer is not None:
            period = report.period
            row = [
                report.iteration,
                report.wall_time / 3600,
                report.sim_steps,
                *(period.metric_means[name] for name in METRIC_NAMES),
                *(period.collect_means[name] for name in COLLECT_STAT_NAMES),
                period.iterations_per_second,
                report.learning_rate,
            ]
            self._csv_writer.writerow(
                f"{value:.6g}" if isinstance(value, float) else str(value) for value in row
            )
            self._csv_file.flush()
        self._refresh()

    @property
    def _it_per_s(self) -> float:
        """Iterations per second over the recent window."""
        total = sum(self._iteration_times)
        return len(self._iteration_times) / total if total > 0 else 0.0

    @property
    def _sim_steps_per_s(self) -> float:
        """Environment steps per second over the recent window."""
        total = sum(self._iteration_times)
        return sum(self._iteration_steps) / total if total > 0 else 0.0

    def _phase_eta(self, phase: str) -> str:
        """ETA for one phase from that phase's own iteration times."""
        if phase == _PHASE_WM:
            remaining = self.wm_only_iterations - min(self._iteration, self.wm_only_iterations)
        else:
            remaining = self.max_iterations - max(self._iteration, self.wm_only_iterations)
        if remaining <= 0:
            return "done"
        times = self._phase_times[phase]
        if not times:
            return ""
        mean_iter = sum(times) / len(times)
        return f"ETA {_fmt_time(mean_iter * remaining)}"

    def _write_tb_scalars(self, scalars: list[tuple[str, Any]], global_step: int) -> None:
        """Write one iteration's scalars as a single event record.

        Per-scalar ``add_scalar`` costs the writer thread one open/write/close
        per record; batching keeps it to one record per iteration. Falls back
        to per-scalar writes if the batched path is unavailable.
        """
        writer = self._tb_writer
        if writer is None or not scalars:
            return
        try:
            event_pb2, summary_pb2 = _tb_proto_modules()
            event = event_pb2.Event(
                wall_time=time.time(),
                step=global_step,
                summary=summary_pb2.Summary(
                    value=[
                        summary_pb2.Summary.Value(tag=tag, simple_value=float(value))
                        for tag, value in scalars
                    ]
                ),
            )
            writer.file_writer.add_event(event)
        except (ImportError, AttributeError, TypeError, ValueError):
            for tag, value in scalars:
                writer.add_scalar(tag, value, global_step)

    def _refresh(self, *, force: bool = False) -> None:
        """Redraw the live panel, rate-limited."""
        if self._live is None:
            return
        now = time.time()
        if (
            not force
            and self._refresh_rate > 0
            and self._last_live_refresh_time is not None
            and now - self._last_live_refresh_time < 1.0 / self._refresh_rate
        ):
            return
        self._last_live_refresh_time = now
        self._live.update(self._build_display(), refresh=True)

    def _sparkline(self, width: int = 32) -> str:
        """The reward history as a sparkline."""
        points = list(self._reward_history)[-width:]
        if not points:
            return ""
        ticks = _SPARKLINE_TICKS if self._unicode_console else _SPARKLINE_ASCII_TICKS
        low, high = min(points), max(points)
        if high - low < 1e-12:
            return ticks[0] * len(points)
        scale = (len(ticks) - 1) / (high - low)
        return "".join(ticks[int((point - low) * scale)] for point in points)

    def _build_header(self) -> Text:
        """The panel header: time, phase, throughput and status."""
        elapsed = time.time() - self._start_time if self._start_time else 0.0
        fields: list[tuple[str, str]] = [
            (f"{'⏱' if self._unicode_console else 'time'} {_fmt_time(elapsed)}", "green"),
        ]
        if self._phase in _PHASE_LABELS:
            eta = self._phase_eta(self._phase)
            if eta:
                fields.append((f"{_PHASE_LABELS[self._phase]} {eta}", "bold magenta"))
        if self._it_per_s > 0:
            fields.append((f"{self._it_per_s:.2f} it/s", "bold green"))
        if self._sim_steps_per_s > 0:
            fields.append((f"{self._sim_steps_per_s:,.0f} steps/s", "bold cyan"))
        if self._status:
            fields.append((self._status, "dim italic"))
        header = Text(no_wrap=True, overflow="ellipsis", justify="center")
        for index, (text, style) in enumerate(fields):
            if index > 0:
                header.append(" | ", style="dim")
            header.append(text, style=style)
        return header

    def _build_metrics_table(self) -> Table:
        """The table of the latest training metrics."""
        table = Table(
            box=box.SIMPLE_HEAVY,
            show_header=True,
            show_edge=False,
            header_style="bold cyan",
            expand=True,
            pad_edge=False,
        )
        table.add_column("Metrics", style="white", no_wrap=True)
        table.add_column("Value", style="yellow", justify="right", width=13, no_wrap=True)
        for key, label in _METRIC_LABELS:
            value = self._metrics[key]
            table.add_row(label, "[dim]—[/]" if value is None else _fmt_number(value))
        return table

    def _build_reward_table(self) -> Table:
        """The reward sparkline and episode statistics."""
        table = Table(
            box=box.SIMPLE_HEAVY,
            show_header=True,
            show_edge=False,
            header_style="bold green",
            expand=True,
            pad_edge=False,
        )
        table.add_column("Reward / Episode", style="white", no_wrap=True)
        table.add_column("Value", justify="right", no_wrap=True)
        recent = list(self._reward_history)
        if recent:
            mean_rew = sum(recent[-50:]) / len(recent[-50:])
            peak_rew = max(recent)
            trend = ""
            if len(recent) >= 10:
                old = sum(recent[-20:-10]) / 10
                new = sum(recent[-10:]) / 10
                if new > old * 1.05:
                    trend = "[green]▲[/]" if self._unicode_console else "[green]+[/]"
                elif new < old * 0.95:
                    trend = "[red]▼[/]" if self._unicode_console else "[red]-[/]"
                else:
                    trend = "[yellow]━[/]" if self._unicode_console else "[yellow]=[/]"
            table.add_row(
                f"[bold]sim_rew[/] {trend}",
                f"Mean [bold green]{mean_rew:.4f}[/] / Peak [dim]{peak_rew:.4f}[/]",
            )
            table.add_row("", f"[green]{self._sparkline()}[/]")
        else:
            table.add_row("[dim]Waiting for data...[/]", "")
        table.add_row("ep_len", "[dim]—[/]" if self._ep_len is None else f"{self._ep_len:.1f}")
        table.add_row(
            "ep_ret_norm",
            "[dim]—[/]" if self._ep_ret_norm is None else _fmt_number(self._ep_ret_norm),
        )
        table.add_row(
            "term_frac",
            "[dim]—[/]" if self._term_frac is None else f"{self._term_frac * 100:.1f}%",
        )
        return table

    def _build_timing_table(self) -> Table:
        """The collect and learn time of the last iteration."""
        table = Table(
            box=box.SIMPLE_HEAVY,
            show_header=True,
            show_edge=False,
            header_style="bold blue",
            expand=True,
            pad_edge=False,
        )
        table.add_column("Timing (per iteration)", style="white", no_wrap=True)
        table.add_column("Value", style="yellow", justify="right", width=16, no_wrap=True)

        def _add_phase(label: str, seconds: float) -> None:
            """One timing row in milliseconds with its share of the iteration."""
            ms = seconds * 1000
            pct = seconds / self._iteration_time * 100.0 if self._iteration_time > 0 else 0.0
            table.add_row(label, f"{ms:>7.1f}ms  {pct:>3.0f}%")

        _add_phase("Collect", self._collect_time)
        _add_phase("Learn", self._learn_time)
        table.add_row("Total", f"{self._iteration_time * 1000:>7.1f}ms  100%")
        return table

    def _build_display(self) -> Panel:
        """The whole panel."""
        if self._console.width >= 96:
            grid = Table.grid(expand=True)
            grid.add_column(ratio=1)
            grid.add_column(width=2)
            grid.add_column(ratio=1)
            grid.add_row(self._build_metrics_table(), "", self._build_reward_table())
        else:
            grid = Table.grid(expand=True)
            grid.add_column()
            grid.add_row(self._build_metrics_table())
            grid.add_row(Text(""))
            grid.add_row(self._build_reward_table())
        title = Text()
        if self._unicode_console:
            title.append(" 🚀")
        title.append(f" {self.algo_name} ", style="bold cyan")
        title.append("|", style="dim")
        title.append(f" {self.env_name} ", style="bold white")
        if self.backend:
            title.append("|", style="dim")
            title.append(f" {self.backend} ", style="bold magenta")
        rows = [
            self._progress,
            self._build_header(),
        ]
        if self._device_info:
            rows.append(Text(self._device_info, style="dim", no_wrap=True, overflow="ellipsis"))
        rows.extend(
            [
                Text(""),
                grid,
                Text(""),
                self._build_timing_table(),
            ]
        )
        return Panel(
            Group(*rows),
            title=title,
            border_style="bright_blue",
            padding=(0, 1),
        )

    def _stop_live(self) -> None:
        """Stop the live display and restore the cursor."""
        live = self._live
        if live is None:
            return
        self._live = None
        self._last_live_refresh_time = None
        try:
            live.update(self._build_display(), refresh=False)
        finally:
            try:
                live.stop()
            finally:
                self._console.show_cursor(True)

    def _close_outputs(self) -> None:
        """Close the CSV file and the TensorBoard writer."""
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None

    def finish(self) -> None:
        """Print the summary panel once and close the outputs."""
        if self._finished:
            return
        self._finished = True
        if self._live is not None:
            self._stop_live()
        elif not self._no_print:
            self._console.print(self._build_display())
        if not self._no_print:
            elapsed = time.time() - self._start_time if self._start_time else 0.0
            lines = [
                "[bold green]Training complete[/]",
                f"  Algo: [cyan]{self.algo_name}[/] | Env: [cyan]{self.env_name}[/]"
                + (f" | Backend: [magenta]{self.backend}[/]" if self.backend else ""),
                f"  Iterations: [yellow]{self._iteration}[/]/{self.max_iterations}",
                f"  Wall time: [yellow]{_fmt_time(elapsed)}[/]",
            ]
            if self._device_info:
                lines.append(f"  [dim]{self._device_info}[/]")
            final = ", ".join(
                f"{label}={_fmt_number(value)}"
                for key, label in _METRIC_LABELS
                if (value := self._metrics[key]) is not None
            )
            if final:
                lines.append(f"  Final: [yellow]{final}[/]")
            if self._last_save:
                lines.append(f"  Last checkpoint: [dim]{self._last_save}[/]")
            self._console.print()
            self._console.print(
                Panel("\n".join(lines), title="[bold]Training Summary[/]", border_style="green")
            )
        self._close_outputs()
        self._closed = True

    def close(self) -> None:
        """Release live terminal state and the output files; no-op after finish()."""
        if self._closed:
            return
        try:
            self._stop_live()
        finally:
            try:
                self._close_outputs()
            finally:
                self._closed = True


__all__ = ["TRAIN_LOG_NAME", "SuperMimicLogger"]
