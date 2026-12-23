#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Sample PCI runtime PM and platform sleep counters without opening a GPU.

Run before idle, then press Enter after idle or a manually requested suspend.
No sleep, power policy change or GPU workload is requested. On Intel, a positive
LPIT system delta measures SLP_S0 residency. This does not certify GPU VRAM
retention. A fresh pre-GSP probe is required to compare tensor rates.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time


# Device resume errors can coexist with a successful suspend cycle.
STATS = ("success", "fail", "failed_resume_noirq", "failed_resume_early", "failed_resume")


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def snapshot(bdf, root=Path("/")):
    pci = root / "sys/bus/pci/devices" / bdf
    if not pci.is_dir():
        raise ValueError(f"Missing PCI device {bdf}")
    states = {}
    for dev in sorted(pci.parent.glob(bdf[:-1] + "?")):
        values = {}
        for attr in ("power_state", "d3cold_allowed", "power/control",
                     "power/runtime_status", "power/runtime_usage",
                     "power/runtime_suspended_time"):
            values[attr] = read(dev / attr)
        states[dev.name] = values
    return states, {
        "mem_sleep": read(root / "sys/power/mem_sleep"),
        "system_SLP_S0_us": read(root / "sys/devices/system/cpu/cpuidle/low_power_idle_system_residency_us"),
        "cpu_PKG_C10_us": read(root / "sys/devices/system/cpu/cpuidle/low_power_idle_cpu_residency_us"),
        **{"suspend_" + name: read(root / "sys/power/suspend_stats" / name)
           for name in STATS},
    }


def client_nodes(bdf, root):
    # Control and UVM nodes can be shared by multiple GPUs. Only include
    # paths attributable to this BDF, including the devnodes service aliases.
    nodes = set()
    info = read(root / "proc/driver/nvidia/gpus" / bdf / "information")
    minor = re.search(r"^Device Minor:\s*(\d+)\s*$", info or "", re.M)
    if minor:
        nodes.update((f"/dev/nvidia{minor[1]}", f"/dev/nvidia-rs-rmapi-gpu{minor[1]}"))
    for node in (root / "sys/bus/pci/devices" / bdf / "drm").glob("*"):
        if re.fullmatch(r"(card|renderD)\d+", node.name):
            nodes.add(f"/dev/dri/{node.name}")
    return nodes


def visible_clients(bdf, root=Path("/")):
    nodes = client_nodes(bdf, root)
    for proc in (root / "proc").glob("[0-9]*"):
        try:
            hits = set()
            for fd in (proc / "fd").iterdir():
                try:
                    target = str(fd.readlink())
                except OSError:
                    continue
                if target in nodes:
                    hits.add(target)
            if hits:
                yield int(proc.name), read(proc / "comm"), sorted(hits)
        except OSError:
            continue  # Restricted or exited while sampling.


def show_clients(bdf):
    print("Visible GPU file descriptors (best effort, not PM usage counts):")
    clients = sorted(visible_clients(bdf))
    for pid, name, paths in clients:
        print(pid, ascii(name), *paths)
    if not clients:
        print("No matching descriptors visible. Permissions and device aliases may limit coverage.")


def delta(before, after):
    try:
        diff = int(after) - int(before)
    except (TypeError, ValueError):
        return None
    return diff if diff >= 0 else None


def system_deltas(initial, final):
    for name in ("system_SLP_S0_us", "cpu_PKG_C10_us", *("suspend_" + s for s in STATS)):
        yield name, delta(initial[name], final[name])


def recent_probes(lines, bdf, start_us):
    # journalctl's monotonic clock excludes system sleep. Discard pre-test
    # messages, including the initial rate from boot.
    prefix = f"nvidia_rs {bdf}:"
    pattern = re.compile(r"pre-GSP tensor speed-select probe \([^)]+\) ([012])\b")
    for line in lines:
        try:
            entry = json.loads(line)
            msg = entry["MESSAGE"]
            stamp = int(entry["__MONOTONIC_TIMESTAMP"])
        except (ValueError, TypeError, KeyError):
            continue
        if stamp <= start_us or not isinstance(msg, str) or not msg.startswith(prefix):
            continue
        match = pattern.search(msg)
        if match:
            yield {"0": "unknown", "1": "half", "2": "full"}[match[1]]


def journal_rates(bdf, start_us):
    try:
        result = subprocess.run(
            ["journalctl", "-k", "-b", "--no-pager", "-o", "json",
             "--grep=pre-GSP tensor speed-select probe"],
            text=True, capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return list(recent_probes(result.stdout.splitlines(), bdf, start_us))


def show(states, system):
    for name, values in states.items():
        print(name, " ".join(f"{k.split('/')[-1]}={v or '?'}" for k, v in values.items()))
    print(" ".join(f"{k}={v or '?'}" for k, v in system.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bdf", help="PCI address including domain, e.g. 0000:01:00.0")
    parser.add_argument("--seconds", type=int, help="sample idle for N seconds instead of waiting for Enter")
    parser.add_argument("--clients", action="store_true",
                        help="list visible per-GPU device descriptors at both samples")
    args = parser.parse_args()
    bdf = args.bdf.lower()
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", bdf):
        parser.error("Invalid PCI address")
    if args.seconds is not None and args.seconds < 1:
        parser.error("Use a positive interval")
    try:
        before, initial = snapshot(bdf)
        show(before, initial)
        if args.clients:
            show_clients(bdf)
        start = time.monotonic_ns() // 1000
        if args.seconds is None:
            input("Press Enter after idle or manual suspend and resume: ")
        else:
            time.sleep(args.seconds)
        after, final = snapshot(bdf)
    except ValueError as exc:
        parser.error(str(exc))
    show(after, final)
    if args.clients:
        show_clients(bdf)
    key = "power/runtime_suspended_time"
    for label, change in [
        ("GPU runtime suspended ms", delta(before[bdf][key], after[bdf][key])),
        *system_deltas(initial, final),
    ]:
        print(f"{label} delta: {change if change is not None else 'unavailable'}")
    rates = journal_rates(bdf, start)
    print("Fresh pre-GSP tensor probes:", ", ".join(rates) or "none visible; retention unknown")


if __name__ == "__main__":
    main()
