"""karak profile: per-node performance from run records.

    karak profile RUN                 the profile of one run
    karak profile RUN_A RUN_B         speedup of B over A, node by node

RUN is a run record directory (``{out}/runs/<time>``), its ``run.json``, or
an ``--out`` base (its latest run). ``--json PATH`` and ``--csv PATH``
write the rows for later comparison across machines and GPU vendors.

Speedup is A's time divided by B's: above 1 means B is faster. A node
that was a cache hit in either run has no speedup, because a cache read
is not the stage's work; profile with ``--no-cache`` runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from karak.flow.record import latest_run_dir

_GB = 2**30


def load_record(spec: str) -> tuple[Path, dict]:
    """(run.json path, record) for a run dir, a run.json, or an out base."""
    path = Path(spec)
    if path.is_file():
        run_json = path
    elif (path / "run.json").is_file():
        run_json = path / "run.json"
    else:
        latest = latest_run_dir(spec)
        if latest is None or not (latest / "run.json").is_file():
            raise SystemExit(f"error: no run record at {spec}")
        run_json = latest / "run.json"
    data = json.loads(run_json.read_text())
    return run_json, data


def node_rows(data: dict) -> list[dict]:
    """One flat row per profiled node, in record order."""
    rows = []
    for node_id, entry in data.get("nodes", {}).items():
        prof = entry.get("profile")
        if prof is None:
            continue
        phases = prof.get("phases", {})
        gpu = prof.get("gpu") or {}
        rows.append({
            "node": node_id,
            "type": entry.get("type"),
            "status": entry.get("status"),
            "device": prof.get("device"),
            "wall_s": prof.get("wall_seconds"),
            "compute_s": phases.get("compute"),
            "load_inputs_s": phases.get("load_inputs"),
            "to_device_s": phases.get("to_device"),
            "to_host_s": phases.get("to_host"),
            "cache_read_s": phases.get("cache_read"),
            "cache_write_s": prof.get("cache_write_seconds"),
            "cpu_s": prof.get("cpu_seconds"),
            "cores": prof.get("effective_cores"),
            "rss_peak_gb": _gb(prof.get("rss_peak_bytes")),
            "h2d_gb": _gb((prof.get("transfer_bytes") or {}).get("to_device")),
            "d2h_gb": _gb((prof.get("transfer_bytes") or {}).get("to_host")),
            # this process when NVML lists it, else the whole device
            "gpu_peak_gb": _gb(gpu["process_peak_bytes"]
                               if gpu.get("process_peak_bytes") is not None
                               else gpu.get("used_peak_bytes")),
            "gpu_util_pct": gpu.get("util_mean_percent"),
            "gpu_energy_j": gpu.get("energy_joules"),
        })
    return rows


def _gb(nbytes) -> float | None:
    return None if nbytes is None else round(nbytes / _GB, 3)


def _ratio(a, b) -> float | None:
    if a is None or b is None or b <= 0:
        return None
    return round(a / b, 2)


def compare_rows(a: dict, b: dict) -> list[dict]:
    """Rows for the nodes both runs share, with speedups of B over A."""
    rows_b = {r["node"]: r for r in node_rows(b)}
    out = []
    for ra in node_rows(a):
        rb = rows_b.get(ra["node"])
        if rb is None:
            continue
        ran = ra["status"] == "ran" and rb["status"] == "ran"
        out.append({
            "node": ra["node"],
            "type": ra["type"],
            "device_a": ra["device"],
            "device_b": rb["device"],
            "status_a": ra["status"],
            "status_b": rb["status"],
            "wall_a_s": ra["wall_s"],
            "wall_b_s": rb["wall_s"],
            "compute_a_s": ra["compute_s"],
            "compute_b_s": rb["compute_s"],
            "transfer_b_s": round((rb["to_device_s"] or 0)
                                  + (rb["to_host_s"] or 0), 4),
            "speedup_wall": _ratio(ra["wall_s"], rb["wall_s"]) if ran else None,
            "speedup_compute": (_ratio(ra["compute_s"], rb["compute_s"])
                                if ran else None),
        })
    return out


def totals(rows: list[dict]) -> dict:
    """Summed wall time of the nodes that ran in both runs."""
    both = [r for r in rows if r["speedup_wall"] is not None]
    wall_a = sum(r["wall_a_s"] for r in both)
    wall_b = sum(r["wall_b_s"] for r in both)
    return {"nodes": len(both), "wall_a_s": round(wall_a, 3),
            "wall_b_s": round(wall_b, 3), "speedup_wall": _ratio(wall_a, wall_b)}


def workload_warnings(a: dict, b: dict) -> list[str]:
    """Reasons the two runs may not be the same work."""
    out = []
    in_a = (a.get("tokens") or {}).get("input")
    in_b = (b.get("tokens") or {}).get("input")
    if in_a != in_b:
        out.append(f"inputs differ: {in_a} vs {in_b}")
    fa = (a.get("flow") or {}).get("source")
    fb = (b.get("flow") or {}).get("source")
    if fa != fb:
        out.append(f"flows differ: {fa} vs {fb}")
    na, nb = a.get("nodes", {}), b.get("nodes", {})
    for node_id in na.keys() & nb.keys():
        pa = {k: v for k, v in (na[node_id].get("params") or {}).items()
              if k != "device"}
        pb = {k: v for k, v in (nb[node_id].get("params") or {}).items()
              if k != "device"}
        if pa and pb and pa != pb:
            keys = sorted(k for k in pa.keys() | pb.keys()
                          if pa.get(k) != pb.get(k))
            out.append(f"{node_id}: params differ beyond device: "
                       + ", ".join(keys))
    return out


def hardware_line(data: dict) -> str:
    hw = data.get("hardware") or {}
    cpu = (hw.get("cpu") or {}).get("model") or "unknown cpu"
    gpus = hw.get("gpus") or []
    gpu = gpus[0].get("name") if gpus else "no gpu"
    device = (data.get("settings") or {}).get("device") or "flow default"
    return f"{cpu} | {gpu} | device: {device}"


def _fmt(value, digits=2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_profile(path: Path, data: dict) -> None:
    from rich.console import Console
    from rich.table import Table

    table = Table(title=f"{path.parent.name}: {hardware_line(data)}")
    cols = [("node", "node"), ("device", "dev"), ("status", "status"),
            ("wall_s", "wall s"), ("compute_s", "compute s"),
            ("to_device_s", "h2d s"), ("to_host_s", "d2h s"),
            ("cache_read_s", "read s"), ("cache_write_s", "write s"),
            ("cores", "cores"), ("rss_peak_gb", "RSS GB"),
            ("gpu_peak_gb", "GPU GB"), ("gpu_util_pct", "GPU %"),
            ("gpu_energy_j", "GPU J")]
    for _, title in cols:
        table.add_column(title, justify="left" if title in ("node", "dev", "status")
                         else "right")
    for row in node_rows(data):
        table.add_row(*(_fmt(row[key]) for key, _ in cols))
    Console().print(table)


def render_compare(pa: Path, a: dict, pb: Path, b: dict, rows: list[dict]) -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.print(f"A {pa.parent.name}: {hardware_line(a)}")
    console.print(f"B {pb.parent.name}: {hardware_line(b)}")
    for line in workload_warnings(a, b):
        console.print(f"[yellow]warning:[/yellow] {line}")
    table = Table(title="speedup of B over A (A time / B time)")
    cols = [("node", "node"), ("device_a", "dev A"), ("device_b", "dev B"),
            ("wall_a_s", "wall A s"), ("wall_b_s", "wall B s"),
            ("speedup_wall", "x wall"), ("compute_a_s", "compute A s"),
            ("compute_b_s", "compute B s"), ("speedup_compute", "x compute"),
            ("transfer_b_s", "B copy s")]
    for _, title in cols:
        table.add_column(title, justify="left" if title in ("node", "dev A", "dev B")
                         else "right")
    for row in rows:
        cells = [_fmt(row[key]) for key, _ in cols]
        if row["speedup_wall"] is None:
            cells[5] = f"{row['status_a']}/{row['status_b']}"
        table.add_row(*cells)
    console.print(table)
    t = totals(rows)
    console.print(f"{t['nodes']} nodes ran in both: {t['wall_a_s']} s -> "
                  f"{t['wall_b_s']} s, speedup {_fmt(t['speedup_wall'])}x")


def _write(rows: list[dict], *, json_path: str | None, csv_path: str | None,
           meta: dict) -> None:
    if json_path:
        Path(json_path).write_text(json.dumps({**meta, "rows": rows}, indent=2))
        print(f"wrote {json_path}")
    if csv_path and rows:
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {csv_path}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="karak profile",
        description="Show the per-node profile of a run, or the speedup of "
                    "run B over run A.",
    )
    p.add_argument("run_a", metavar="RUN",
                   help="run dir, run.json, or --out base (latest run)")
    p.add_argument("run_b", metavar="RUN_B", nargs="?",
                   help="second run: show B's speedup over A")
    p.add_argument("--json", metavar="PATH", help="write the rows as JSON")
    p.add_argument("--csv", metavar="PATH", help="write the rows as CSV")
    return p


def profile_main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    pa, a = load_record(args.run_a)
    if args.run_b is None:
        rows = node_rows(a)
        if not rows:
            print(f"{pa}: no node profiles (record version "
                  f"{a.get('record_version')}; profiles start at version 2)")
            return 1
        render_profile(pa, a)
        _write(rows, json_path=args.json, csv_path=args.csv,
               meta={"run": str(pa), "hardware": a.get("hardware")})
        return 0
    pb, b = load_record(args.run_b)
    rows = compare_rows(a, b)
    if not rows:
        print("no profiled nodes in common")
        return 1
    render_compare(pa, a, pb, b, rows)
    _write(rows, json_path=args.json, csv_path=args.csv,
           meta={"run_a": str(pa), "run_b": str(pb),
                 "warnings": workload_warnings(a, b),
                 "hardware_a": a.get("hardware"),
                 "hardware_b": b.get("hardware"), "totals": totals(rows)})
    return 0


if __name__ == "__main__":
    sys.exit(profile_main())
