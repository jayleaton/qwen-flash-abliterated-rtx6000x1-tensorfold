"""The node's GPUs as [memory used MiB, memory total MiB, temperature C, power limit W] rows, None where unsaid."""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
from pathlib import Path

AMD_VENDOR = "0x1002"
SYSFS = Path("/sys")
MIB = 1048576
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TOPO_LINK = re.compile(r"^(PIX|PXB|PHB|NODE|SYS|NV\d+|NVB)$")


def num(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def devices(sysfs: Path = SYSFS, visible: str | None = None) -> list[list]:
    """One row a device: nvidia-smi's, else the AMD cards in sysfs, else rocm-smi's. AMD rows are the cards
    HIP_VISIBLE_DEVICES names (visible, else the environment's), else the discrete ones."""
    visible = os.environ.get("HIP_VISIBLE_DEVICES") if visible is None else visible
    return nvidia_smi() or amd_sysfs(sysfs, visible) or discrete(rocm_smi())


def discrete(rows: list[list]) -> list[list]:
    """The rows of discrete cards: one with at most a quarter of the largest card's memory is an integrated GPU's."""
    largest = max((row[1] for row in rows if row[1] is not None), default=None)
    return [row for row in rows if largest is None or row[1] is None or row[1] > largest / 4]


def hip_order(root: Path = SYSFS) -> list[Path]:
    """HIP's device order: the KFD topology's GPU nodes (any SIMDs) in node order, each as its PCI device."""
    order = []
    for node in sorted(root.glob("class/kfd/kfd/topology/nodes/[0-9]*"), key=lambda p: int(p.name)):
        props = dict(line.split()[:2] for line in _read(node / "properties").splitlines() if len(line.split()) > 1)
        if num(props.get("simd_count")) and "drm_render_minor" in props:
            order.append((root / f"class/drm/renderD{props['drm_render_minor']}" / "device").resolve())
    return order


def pinned(root: Path, visible: str | None) -> list[Path] | None:
    """The PCI devices HIP_VISIBLE_DEVICES ordinals name, in its order; None when unset, not ordinals or unmapped."""
    ordinals = [v.strip() for v in (visible or "").split(",") if v.strip()]
    order = hip_order(root) if ordinals and all(v.isdigit() for v in ordinals) else []
    return [order[int(v)] for v in ordinals if int(v) < len(order)] if order else None


def _run(argv: list[str]) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def nvidia_smi() -> list[list]:
    query = "--query-gpu=memory.used,memory.total,temperature.gpu,power.limit"
    out = _run(["nvidia-smi", query, "--format=csv,noheader,nounits"])
    rows = [[num(v) for v in line.split(",")] for line in out.splitlines()]
    return [row for row in rows if len(row) == 4]


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def amd_sysfs(root: Path = SYSFS, visible: str | None = None) -> list[list]:
    """The AMD cards under class/drm that visible pins (else the discrete ones), each its junction (else hottest)
    sensor and its power cap."""
    cards = {}
    for dev in sorted(root.glob("class/drm/card[0-9]*/device")):
        if _read(dev / "vendor").lower() != AMD_VENDOR:
            continue
        total, used = num(_read(dev / "mem_info_vram_total")), num(_read(dev / "mem_info_vram_used"))
        temps, junction = [], []
        for sensor in dev.glob("hwmon/hwmon*/temp[0-9]*_input"):
            milli = num(_read(sensor))
            if milli is not None:
                temps.append(milli / 1000)
                if _read(sensor.with_name(sensor.name.replace("_input", "_label"))) == "junction":
                    junction.append(milli / 1000)
        caps = [num(_read(p)) for p in dev.glob("hwmon/hwmon*/power1_cap")]
        caps = [c / 1e6 for c in caps if c is not None]
        used_mib, total_mib = (used / MIB if used is not None else None), (total / MIB if total is not None else None)
        row = [used_mib, total_mib, max(junction or temps, default=None), min(caps, default=None)]
        if any(v is not None for v in row):
            cards[dev.resolve()] = row
    order = pinned(root, visible)
    return [cards[dev] for dev in order if dev in cards] if order is not None else discrete(list(cards.values()))


def rocm_smi() -> list[list]:
    """rocm-smi's JSON, a table a card; its key names vary by release, so each value is found by a word in its key."""
    try:
        data = json.loads(_run(["rocm-smi", "--showmeminfo", "vram", "--showtemp", "--showmaxpower", "--json"]))
    except ValueError:
        return []
    rows = []
    for key, card in data.items() if isinstance(data, dict) else ():
        if not (re.fullmatch(r"card\d+", key) and isinstance(card, dict)):
            continue
        field = {k.lower(): num(re.sub(r"[^0-9.]", "", str(v)) or None) for k, v in card.items()}
        used = next((v for k, v in field.items() if "vram" in k and "used" in k), None)
        total = next((v for k, v in field.items() if "vram" in k and "total" in k and "used" not in k), None)
        temps = {k: v for k, v in field.items() if "temperature" in k and v is not None}
        temp = next((v for k, v in temps.items() if "junction" in k), max(temps.values(), default=None))
        cap = next((v for k, v in field.items() if "power" in k and ("max" in k or "cap" in k)), None)
        rows.append([used and used / MIB, total and total / MIB, temp, cap])
    return [row for row in rows if any(v is not None for v in row)]


def parse_nvidia_topo(text: str) -> str | None:
    """Off-diagonal GPU-to-GPU interconnect tokens from nvidia-smi topo -m (e.g. NODE, PIX, NV4), redacted."""
    clean = ANSI.sub("", text)
    gpu_rows: list[list[str]] = []
    for line in clean.splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if parts and re.fullmatch(r"GPU\d+", parts[0]):
            gpu_rows.append(parts[1:])
    if not gpu_rows:
        return None
    if len(gpu_rows) == 1:
        return "single"
    count = len(gpu_rows)
    links = sorted(
        {
            gpu_rows[i][j]
            for i in range(count)
            for j in range(min(count, len(gpu_rows[i])))
            if i != j and TOPO_LINK.fullmatch(gpu_rows[i][j])
        }
    )
    return "/".join(links) if links else None


def machine_info(visible: str | None = None, sysfs: Path = SYSFS) -> dict:
    """Redacted machine hardware facts for receipts: GPU SKU, count, power cap W, card topology and CPU arch."""
    info: dict = {
        "gpu_sku": None,
        "gpu_count": None,
        "power_cap_w": None,
        "card_topology": None,
        "arch": platform.machine(),
    }
    nv = _run(["nvidia-smi", "--query-gpu=name,power.limit", "--format=csv,noheader,nounits"])
    nv_rows = [[c.strip() for c in line.split(",", 1)] for line in nv.splitlines() if "," in line]
    if nv_rows:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
        ords = [int(v.strip()) for v in (vis or "").split(",") if v.strip().isdigit()]
        picked = [nv_rows[i] for i in ords if i < len(nv_rows)] if ords else nv_rows
        if picked:
            skus = list(dict.fromkeys(r[0] for r in picked if r[0]))
            caps = [c for r in picked if (c := num(r[1])) is not None]
            info["gpu_sku"] = " + ".join(skus) if skus else None
            info["gpu_count"] = len(picked)
            info["power_cap_w"] = min(caps) if caps else None
            info["card_topology"] = (
                "single" if len(picked) == 1 else parse_nvidia_topo(_run(["nvidia-smi", "topo", "-m"]))
            )
            return info
    amd = amd_sysfs(sysfs, visible) or discrete(rocm_smi())
    if amd:
        caps = [r[3] for r in amd if r[3] is not None]
        info["gpu_count"] = len(amd)
        info["power_cap_w"] = min(caps) if caps else None
        info["card_topology"] = "single" if len(amd) == 1 else "pcie"
        info["gpu_sku"] = _amd_sku()
    return info


def _amd_sku() -> str | None:
    try:
        data = json.loads(_run(["rocm-smi", "--showproductname", "--json"]))
    except ValueError:
        return None
    names = []
    for key, card in data.items() if isinstance(data, dict) else ():
        if re.fullmatch(r"card\d+", key) and isinstance(card, dict):
            for k, v in card.items():
                if any(w in k.lower() for w in ("series", "model", "name")) and isinstance(v, str) and v.strip():
                    if v.strip() not in names:
                        names.append(v.strip())
                    break
    return " + ".join(names) if names else None
