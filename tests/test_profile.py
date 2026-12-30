"""Per-node profiles in run records (flow.profile)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from karak import accel
from karak.flow import profile
from karak.flow.executor import run
from karak.flow.record import RunRecord
from test_flow_end_to_end import _test_graph, scene_dir  # noqa: F401 (fixture)


class FakeProbe:
    vendor = "fake"

    def __init__(self):
        self.energy = 1000.0

    def info(self):
        return [{"index": 0, "vendor": "fake", "name": "Fake GPU"}]

    def sample(self, pids):
        return {"used_bytes": 5 * 2**20, "process_bytes": 2 * 2**20,
                "util_percent": 50.0, "power_watts": 100.0}

    def energy_mj(self):
        self.energy += 2000.0
        return self.energy


def test_phase_times_add_up():
    prof = profile.NodeProfile(None, interval=0)
    prof.start()
    with prof.phase("compute"):
        time.sleep(0.02)
    with prof.phase("compute"):
        time.sleep(0.02)
    out = prof.finish()
    assert out["device"] == "cpu"
    assert 0.035 < out["phases"]["compute"] <= out["wall_seconds"]
    assert "gpu" not in out
    assert out["samples"] == 2   # interval 0: start and finish only


def test_cpu_seconds_and_effective_cores():
    prof = profile.NodeProfile(None, interval=0)
    prof.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.2:
        sum(range(1000))
    out = prof.finish()
    assert out["cpu_seconds"] > 0.1
    assert 0.5 < out["effective_cores"] < 1.5


def test_sampler_sees_rss_peak_and_delta():
    prof = profile.NodeProfile(None, interval=0.01)
    prof.start()
    block = np.ones(64 * 2**20 // 8)   # 64 MiB, kept to the end
    time.sleep(0.05)
    out = prof.finish()
    assert out["samples"] > 2
    assert out["rss_peak_bytes"] >= 64 * 2**20
    assert out["rss_delta_bytes"] > 32 * 2**20
    del block


def test_gpu_fields_come_from_the_probe_on_cuda_nodes():
    prof = profile.NodeProfile(FakeProbe(), interval=0.01, device="cuda")
    prof.start()
    prof.add_bytes("to_device", 100)
    time.sleep(0.03)
    out = prof.finish()
    gpu = out["gpu"]
    assert gpu["used_peak_bytes"] == 5 * 2**20
    assert gpu["process_peak_bytes"] == 2 * 2**20
    assert gpu["util_mean_percent"] == 50.0
    assert gpu["power_mean_watts"] == 100.0
    assert gpu["energy_joules"] == 2.0
    assert out["transfer_bytes"] == {"to_device": 100, "to_host": 0}


def test_cpu_nodes_do_not_sample_the_gpu():
    prof = profile.NodeProfile(FakeProbe(), interval=0, device="cpu")
    prof.start()
    assert "gpu" not in prof.finish()


def test_hardware_info_describes_cpu_ram_and_gpus():
    hw = profile.hardware_info(FakeProbe())
    assert hw["cpu"]["logical_cores"] >= 1
    assert hw["memory_bytes"] > 0
    assert hw["gpu_probe"] == "FakeProbe"
    assert hw["gpus"][0]["name"] == "Fake GPU"
    assert profile.hardware_info(None)["gpus"] == []


def _run(tmp_path, scene_dir, *, cache=True, interval=0.01):  # noqa: F811
    graph = _test_graph(scene_dir)
    out = str(tmp_path / "out" / "base")
    record = RunRecord(out, graph, argv=["run"], source="test", tokens={},
                       settings={}, overrides={})
    run(graph, input_path=str(scene_dir[0]), out_base=out,
        work_dir=str(tmp_path / "work"), cache=cache, record=record,
        profile_interval=interval)
    return json.loads((record.path / "run.json").read_text())


def test_run_record_has_hardware_and_node_profiles(tmp_path, scene_dir):  # noqa: F811
    data = _run(tmp_path, scene_dir)
    assert data["record_version"] == 2
    assert data["hardware"]["cpu"]["logical_cores"] >= 1
    for node_id, entry in data["nodes"].items():
        if entry["status"] == "skipped":
            continue
        prof = entry["profile"]
        assert prof["wall_seconds"] <= entry["seconds"] + 1e-3, node_id
        assert "compute" in prof["phases"], node_id
        assert prof["cpu_seconds"] >= 0
    # outputs go to the cache on the writer thread: timed per node
    assert data["nodes"]["src"]["profile"]["cache_write_seconds"] > 0


def test_cached_nodes_record_the_cache_read(tmp_path, scene_dir):  # noqa: F811
    _run(tmp_path, scene_dir)
    data = _run(tmp_path, scene_dir)
    src = data["nodes"]["src"]
    assert src["status"] == "cached"
    assert "cache_read" in src["profile"]["phases"]
    assert "compute" not in src["profile"]["phases"]


def test_no_cache_run_still_profiles(tmp_path, scene_dir):  # noqa: F811
    data = _run(tmp_path, scene_dir, cache=False, interval=0)
    assert data["nodes"]["src"]["profile"]["samples"] == 2
    assert "cache_write_seconds" not in data["nodes"]["src"]["profile"]


def test_runs_without_a_record_skip_profiling(tmp_path, scene_dir):  # noqa: F811
    summary = run(_test_graph(scene_dir), input_path=str(scene_dir[0]),
                  out_base=str(tmp_path / "o"), work_dir=str(tmp_path / "w"))
    assert summary["src"]["seconds"] > 0


@pytest.mark.skipif(not accel.cuda_available(), reason="needs a CUDA GPU")
def test_nvidia_probe_reads_the_local_gpu():
    probe = profile.gpu_probe()
    info = probe.info()
    assert info[0]["vendor"] == "nvidia"
    assert info[0]["memory_bytes"] > 0
    s = probe.sample({__import__("os").getpid()})
    assert s["used_bytes"] > 0


def _fake_record(statuses, wall, compute, device="cpu"):
    return {
        "record_version": 2,
        "settings": {"device": device},
        "hardware": {"cpu": {"model": "CPU X"}, "gpus": [{"name": "GPU Y"}]},
        "nodes": {
            node: {"type": "t", "status": st,
                   "profile": {"device": device, "wall_seconds": w,
                               "phases": {"compute": c}, "cpu_seconds": w}}
            for node, st, w, c in zip(("a", "b", "c"), statuses, wall, compute)
        },
    }


def test_compare_gives_speedup_only_for_nodes_that_ran_in_both():
    from karak.cli.profile import compare_rows, totals

    a = _fake_record(["ran", "ran", "ran"], [10.0, 4.0, 1.0], [9.0, 3.0, 1.0])
    b = _fake_record(["ran", "ran", "cached"], [2.0, 4.0, 0.1], [1.0, 3.0, 0.0],
                     device="cuda")
    rows = {r["node"]: r for r in compare_rows(a, b)}
    assert rows["a"]["speedup_wall"] == 5.0
    assert rows["a"]["speedup_compute"] == 9.0
    assert rows["b"]["speedup_wall"] == 1.0
    assert rows["c"]["speedup_wall"] is None   # a cache hit is no speedup
    t = totals(list(rows.values()))
    assert t == {"nodes": 2, "wall_a_s": 14.0, "wall_b_s": 6.0,
                 "speedup_wall": 2.33}


def test_profile_command_reads_out_base_and_writes_csv(tmp_path, scene_dir):  # noqa: F811
    from karak.cli.main import main

    _run(tmp_path, scene_dir, cache=False, interval=0)
    _run(tmp_path, scene_dir, cache=False, interval=0)
    base = tmp_path / "out" / "base"
    runs = sorted(p for p in (base / "runs").iterdir()
                  if p.is_dir() and not p.is_symlink())
    csv_path = tmp_path / "rows.csv"
    assert main(["profile", str(base), "--csv", str(csv_path)]) == 0
    assert csv_path.read_text().startswith("node,type,status,device,wall_s")
    json_path = tmp_path / "cmp.json"
    assert main(["profile", str(runs[0]), str(runs[1] / "run.json"),
                 "--json", str(json_path)]) == 0
    cmp = json.loads(json_path.read_text())
    assert cmp["totals"]["nodes"] >= 5
    assert cmp["hardware_a"]["cpu"]["logical_cores"] >= 1


def test_profile_command_on_an_old_record(tmp_path):
    from karak.cli.main import main

    (tmp_path / "run.json").write_text(json.dumps(
        {"record_version": 1, "nodes": {"a": {"status": "ran", "seconds": 1}}}))
    assert main(["profile", str(tmp_path)]) == 1


# ------------------------------------------------- review fixes (2026-12-30)

from test_executor import (  # noqa: E402,F401 (fixtures)
    _device_chain, _device_stages, _fake_stages, fake_cuda)


def _record_for(graph, tmp_path):
    return RunRecord(str(tmp_path / "o"), graph, argv=[], source="test",
                     tokens={}, settings={}, overrides={})


def _sampler_threads():
    import threading

    return [t for t in threading.enumerate()
            if t.name == "karak-profile" and t.is_alive()]


def test_device_copies_are_counted_by_direction(
        tmp_path, fake_cuda, _device_stages, monkeypatch):  # noqa: F811
    monkeypatch.setattr(accel, "synchronize", lambda: None)
    monkeypatch.setattr(profile, "gpu_probe", lambda: FakeProbe())
    graph = _device_chain(n=64)
    record = _record_for(graph, tmp_path)
    run(graph, out_base=str(tmp_path / "o"), work_dir=str(tmp_path / "w"),
        cache=False, record=record, profile_interval=0)
    nodes = json.loads((record.path / "run.json").read_text())["nodes"]
    nbytes = 64 * 64 * 4
    d1, s = nodes["d1"]["profile"], nodes["s"]["profile"]
    assert d1["transfer_bytes"] == {"to_device": nbytes, "to_host": nbytes}
    assert "to_device" in d1["phases"] and "gpu" in d1
    # the host step reads d2's device output: a device-to-host copy
    assert s["transfer_bytes"]["to_host"] == nbytes
    assert "to_host" in s["phases"] and "to_device" not in s["phases"]
    assert "gpu" not in s


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_no_sampler_thread_survives_a_failed_node(
        tmp_path, scene_dir, monkeypatch, error):  # noqa: F811
    from karak.stages import registry

    def boom(self, inputs, params):
        time.sleep(0.05)
        raise error("boom")

    monkeypatch.setattr(registry.get("pca"), "apply", boom)
    graph = _test_graph(scene_dir)
    record = _record_for(graph, tmp_path)
    with pytest.raises((KeyboardInterrupt, Exception)):
        run(graph, input_path=str(scene_dir[0]), out_base=str(tmp_path / "o"),
            work_dir=str(tmp_path / "w"), record=record, profile_interval=0.01)
    assert _sampler_threads() == []


def test_no_sampler_thread_survives_a_cache_read_error(
        tmp_path, scene_dir, monkeypatch):  # noqa: F811
    import karak.flow.executor as executor

    graph = _test_graph(scene_dir)
    kw = dict(input_path=str(scene_dir[0]), out_base=str(tmp_path / "o"),
              work_dir=str(tmp_path / "w"), profile_interval=0.01)
    run(graph, record=_record_for(graph, tmp_path), **kw)

    def broken(*a, **k):
        raise OSError("disk gone")

    monkeypatch.setattr(executor, "load_payload", broken)
    with pytest.raises(OSError):
        run(graph, record=_record_for(graph, tmp_path), **kw)
    assert _sampler_threads() == []


def _burn(seconds):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        sum(range(1000))
    return seconds


def test_worker_cpu_counts_without_the_sampler():
    """Pool workers that exit inside the node still count (forkserver)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    prof = profile.NodeProfile(None, interval=0)
    prof.start()
    with ProcessPoolExecutor(2, mp_context=mp.get_context("forkserver")) as ex:
        list(ex.map(_burn, [0.4, 0.4]))
    out = prof.finish()
    assert out["cpu_seconds"] > 0.6


def test_compare_warns_when_the_work_differs():
    from karak.cli.profile import workload_warnings

    a = {"tokens": {"input": "x"}, "flow": {"source": "builtin:tiled"},
         "nodes": {"n": {"params": {"k": 1, "device": "cpu"}}}}
    b = {"tokens": {"input": "x"}, "flow": {"source": "builtin:tiled"},
         "nodes": {"n": {"params": {"k": 1, "device": "cuda"}}}}
    assert workload_warnings(a, b) == []
    b["tokens"]["input"] = "y"
    b["nodes"]["n"]["params"]["k"] = 2
    warnings = workload_warnings(a, b)
    assert warnings[0] == "inputs differ: x vs y"
    assert warnings[1] == "n: params differ beyond device: k"
