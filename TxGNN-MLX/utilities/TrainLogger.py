import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore
from rich.console import Console  # type: ignore
from rich.panel import Panel  # type: ignore
from rich.progress import (  # type: ignore
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table  # type: ignore

EdgeType = tuple[str, str, str]


def _format_key(key: Any) -> str:
    if isinstance(key, tuple):
        return "__".join(str(part) for part in key)
    return str(key)


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {_format_key(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    return str(value)


def _format_scalar(key: str, value: Any) -> str:
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if key.lower() == "lr":
            return f"{value:.5f}"
        return f"{value:.4f}"
    return str(value)


class TrainLogger:
    console: Console
    log_path: Path | None
    enabled: bool
    history: list[dict[str, Any]]

    def __init__(
        self,
        log_path: str | Path | None = None,
        enabled: bool = True,
        console: Console | None = None,
    ) -> None:
        self.console = console if console is not None else Console()
        self.enabled = enabled
        self.history = []
        if log_path is not None:
            self.log_path = Path(log_path)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            self.log_path = None

    def info(self, message: str) -> None:
        if self.enabled:
            self.console.print(message)

    def banner(self, title: str, subtitle: str | None = None) -> None:
        if not self.enabled:
            return
        body = f"[bold]{title}[/bold]"
        if subtitle is not None:
            body = f"{body}\n[dim]{subtitle}[/dim]"
        self.console.print(Panel(body, expand=False, border_style="cyan"))

    def log_metrics(
        self,
        stage: str,
        metrics: dict[str, Any],
        *,
        epoch: int | None = None,
        step: int | None = None,
        show: bool = True,
    ) -> None:
        record: dict[str, Any] = {
            "timestamp": time.time(),
            "stage": stage,
            "epoch": epoch,
            "step": step,
            **metrics,
        }
        self.history.append(record)

        if self.log_path is not None:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(_to_jsonable(record)) + "\n")

        if not (show and self.enabled):
            return

        parts: list[str] = [f"[bold cyan]\\[{stage}][/bold cyan]"]
        if epoch is not None:
            parts.append(f"epoch=[bold]{epoch}[/bold]")
        if step is not None:
            parts.append(f"step=[bold]{step}[/bold]")
        for k, v in metrics.items():
            parts.append(f"{k}={_format_scalar(k, v)}")
        self.console.print("  ".join(parts))

    def log_relation_table(
        self,
        title: str,
        auroc_rel: dict[EdgeType, float],
        auprc_rel: dict[EdgeType, float],
        *,
        dd_only: bool = True,
        dd_etypes: Sequence[EdgeType] = (),
    ) -> None:
        if not self.enabled:
            return
        dd_set = set(dd_etypes)
        table = Table(title=title, header_style="bold magenta")
        table.add_column("Relation", style="white")
        table.add_column("AUROC", justify="right", style="green")
        table.add_column("AUPRC", justify="right", style="cyan")

        for etype, auroc in auroc_rel.items():
            if dd_only and dd_set and etype not in dd_set:
                continue
            auprc = auprc_rel.get(etype, float("nan"))
            table.add_row(str(etype), f"{auroc:.4f}", f"{auprc:.4f}")

        if table.row_count > 0:
            self.console.print(table)

    def log_ranking_table(
        self,
        title: str,
        rows: Sequence[dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return
        table = Table(title=title, header_style="bold magenta")
        table.add_column("Rank", justify="right", style="bold")
        table.add_column("Drug ID", style="dim")
        table.add_column("Drug Name", style="white")
        table.add_column("Score", justify="right", style="green")
        table.add_column("Logit", justify="right", style="cyan")

        for row in rows:
            table.add_row(
                str(row["rank"]),
                str(row["drug_id"]),
                str(row["drug_name"]),
                f"{float(row['score']):.4f}",
                f"{float(row['logit']):.4f}",
            )
        self.console.print(table)

    def log_margin_ranking_table(
        self,
        title: str,
        rows: Sequence[dict[str, Any]],
    ) -> None:
        if not self.enabled:
            return
        table = Table(title=title, header_style="bold magenta")
        table.add_column("Rank", justify="right", style="bold")
        table.add_column("Drug ID", style="dim")
        table.add_column("Drug Name", style="white")
        table.add_column("Net Score", justify="right", style="bold green")
        table.add_column("Ind", justify="right", style="green")
        table.add_column("Contra", justify="right", style="red")
        table.add_column("Margin", justify="right", style="cyan")

        for row in rows:
            table.add_row(
                str(row["rank"]),
                str(row["drug_id"]),
                str(row["drug_name"]),
                f"{float(row['net_score']):.4f}",
                f"{float(row['indication_score']):.4f}",
                f"{float(row['contraindication_score']):.4f}",
                f"{float(row['margin_logit']):+.4f}",
            )
        self.console.print(table)

    def progress(self, description: str = "") -> Progress:
        return Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console,
            disable=not self.enabled,
            transient=True,
        )
