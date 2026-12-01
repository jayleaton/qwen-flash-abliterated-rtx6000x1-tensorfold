"""Read a shared hardware profile, hardware/NAME.toml, in the format of hardware/README.md."""

from __future__ import annotations

import platform
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import node
from .manifest import NAME, VAR, ManifestError

GFX_NAME = re.compile(r"\b(gfx[0-9a-f]{3,4})\b")

HARDWARE_DIR = Path(__file__).resolve().parents[2] / "hardware"
KEYS = {
    "": {"chip", "comm", "memory", "nvme", "roofline", "thermal", "power", "bench"},
    "chip": {"arch", "gpu", "ranks", "max_ranks", "sku", "memory_gib", "unified"},
    "comm": {"transport", "env", "multi_card_env", "numa"},
    "memory": {"floor_gib", "gate_gib", "drop_caches"},
    "nvme": {"path", "capacity_gib", "min_free_gib", "daily_gib", "ram_cache_gib", "read_gbps"},
    "roofline": {"fp4_tflops", "fp8_tflops", "bf16_tflops", "dram_gbps", "l2_gbps", "source", "receipt"},
    "thermal": {"pause_c", "resume_c", "hard_c", "hard_hold_s"},
    "power": {"limit_w", "clock_max_mhz"},
    "bench": {"note"},
}
ROOFLINE_METRICS = ("fp4_tflops", "fp8_tflops", "bf16_tflops", "dram_gbps", "l2_gbps")
TRANSPORTS = {"pcie-p2p", "nvlink", "roce", "none"}
NUMA_MODES = {"same-node", "any"}


@dataclass(frozen=True)
class Hardware:
    """The facts a recipe's launch reads from its hardware profile."""

    name: str
    arch: int | str
    gpu: str
    ranks: int
    transport: str
    env: dict[str, str]
    unified: bool = False
    floor_gib: float | None = None
    drop_caches: bool = False
    thermal: dict[str, float] = field(default_factory=dict)
    power: dict[str, float] = field(default_factory=dict)
    multi_card_env: dict[str, str] = field(default_factory=dict)
    max_ranks: int | None = None
    sku: str | None = None
    memory_gib: float | None = None
    numa: str | None = None
    nvme: dict[str, object] = field(default_factory=dict)
    roofline: dict[str, object] = field(default_factory=dict)

    def comm_env(self, ranks: int = 1) -> dict[str, str]:
        """Comm env for a launch of RANKS ranks: always env, plus multi_card_env when ranks > 1."""
        return {**self.env, **(self.multi_card_env if ranks > 1 else {})}

    def nvme_flags(self, parallel: int = 1, nvme_path: str | None = None) -> dict[str, object]:
        """Default NVMe offload serve flags sized from [nvme] and concurrency PARALLEL (never shrinks context)."""
        if not self.nvme:
            return {"prompt-cache-disk": nvme_path} if nvme_path else {}
        out: dict[str, object] = {}
        disk_path = nvme_path or self.nvme.get("path")
        if disk_path:
            out["prompt-cache-disk"] = disk_path
        if "ram_cache_gib" in self.nvme:
            base_ram = int(self.nvme["ram_cache_gib"])
            # On unified memory, trim RAM prompt cache modestly at high concurrency while keeping NVMe active.
            if self.unified and parallel > 8:
                base_ram = max(8, base_ram - (parallel - 8))
            out["prompt-cache-gib"] = max(4, base_ram)
        if "capacity_gib" in self.nvme:
            cap = int(self.nvme["capacity_gib"])
            out["spill-gib"] = cap
            out["learn-gib"] = cap
        if "min_free_gib" in self.nvme:
            out["learn-min-free-gib"] = int(self.nvme["min_free_gib"])
        if "daily_gib" in self.nvme:
            out["learn-daily-gib"] = int(self.nvme["daily_gib"])
        return out

    @property
    def all_env(self) -> dict[str, str]:
        """Every env variable owned by this hardware profile across single- and multi-card launches."""
        return {**self.env, **self.multi_card_env}


def load(name: str, directory: Path = HARDWARE_DIR) -> Hardware:
    path = directory / f"{name}.toml"
    if not NAME.fullmatch(name) or not path.is_file():
        raise ManifestError(f"no hardware profile {name} ({path})")
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as err:
        raise ManifestError(f"{path}: {err}") from None
    for table, allowed in KEYS.items():
        section = data if not table else data.get(table, {})
        unknown = sorted(set(section) - allowed)
        if not isinstance(section, dict) or unknown:
            raise ManifestError(f"{path} [{table or 'top'}]: unknown key {', '.join(unknown)}")
    chip, comm = data.get("chip", {}), data.get("comm", {})
    arch, gpu, ranks = chip.get("arch"), chip.get("gpu"), chip.get("ranks")
    if not isinstance(arch, (int, str)) or not isinstance(gpu, str) or not isinstance(ranks, int) or ranks < 1:
        raise ManifestError(f"{path} [chip]: arch, gpu and ranks (a positive count) are required")
    max_ranks = chip.get("max_ranks")
    if max_ranks is not None and (type(max_ranks) is not int or max_ranks < ranks):
        raise ManifestError(f"{path} [chip]: max_ranks must be a whole number >= ranks")
    sku = chip.get("sku")
    if sku is not None and (not isinstance(sku, str) or not sku):
        raise ManifestError(f"{path} [chip]: sku must be a non-empty string")
    mem_gib = chip.get("memory_gib")
    if mem_gib is not None and (not isinstance(mem_gib, (int, float)) or isinstance(mem_gib, bool) or mem_gib <= 0):
        raise ManifestError(f"{path} [chip]: memory_gib must be a positive number")
    transport, env = comm.get("transport"), comm.get("env", {})
    multi_env = comm.get("multi_card_env", {})
    numa = comm.get("numa")
    if transport not in TRANSPORTS:
        raise ManifestError(f"{path} [comm]: transport must be one of {', '.join(sorted(TRANSPORTS))}")
    if numa is not None and numa not in NUMA_MODES:
        raise ManifestError(f"{path} [comm]: numa must be one of {', '.join(sorted(NUMA_MODES))}")
    for label, mapping in (("env", env), ("multi_card_env", multi_env)):
        if not isinstance(mapping, dict) or not all(
            VAR.fullmatch(k) and isinstance(v, str) for k, v in mapping.items()
        ):
            raise ManifestError(f"{path} [comm]: {label} maps UPPER_CASE names to strings")
        unknown = [f"{k} = {v}" for k, v in mapping.items() if v.startswith("@") and v[1:] not in node.NAMES]
        if unknown:
            raise ManifestError(f"{path} [comm]: {', '.join(unknown)}: the node resolves {', '.join(node.NAMES)}")
    memory, nvme, roofline, thermal, power = (
        data.get("memory", {}),
        data.get("nvme", {}),
        data.get("roofline", {}),
        data.get("thermal", {}),
        data.get("power", {}),
    )
    if nvme:
        if "path" in nvme and (not isinstance(nvme["path"], str) or not nvme["path"]):
            raise ManifestError(f"{path} [nvme]: path must be a non-empty string")
        num_nvme = {k: nvme[k] for k in nvme if k != "path"}
        if bad := [k for k, v in num_nvme.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0]:
            raise ManifestError(f"{path} [nvme]: {', '.join(bad)} must be positive numbers")
    if roofline:
        if roofline.get("source") != "measured":
            raise ManifestError(
                f'{path} [roofline]: source must be "measured" (run recipe roofline-probe; never use spec sheets)'
            )
        ref = roofline.get("receipt")
        if not isinstance(ref, str) or not ref:
            raise ManifestError(f"{path} [roofline]: receipt must name the roofline-probe receipt")
        present = {k: roofline[k] for k in ROOFLINE_METRICS if k in roofline}
        if not present:
            raise ManifestError(
                f"{path} [roofline]: record at least one measured ceiling ({', '.join(ROOFLINE_METRICS)})"
            )
        if bad := [k for k, v in present.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0]:
            raise ManifestError(f"{path} [roofline]: {', '.join(bad)} must be positive numbers")
    for table, section in (
        ("memory", {k: memory[k] for k in ("floor_gib",) if k in memory}),
        ("thermal", thermal),
        ("power", power),
    ):
        if bad := [k for k, v in section.items() if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0]:
            raise ManifestError(f"{path} [{table}]: {', '.join(bad)} must be numbers")
    if not isinstance(memory.get("drop_caches", False), bool) or not isinstance(chip.get("unified", False), bool):
        raise ManifestError(f"{path}: [chip] unified and [memory] drop_caches are true or false")
    ladder = [thermal[k] for k in ("resume_c", "pause_c", "hard_c") if k in thermal]
    if ladder != sorted(ladder):
        raise ManifestError(f"{path} [thermal]: resume_c, pause_c and hard_c must rise in that order")
    return Hardware(
        name,
        arch,
        gpu,
        ranks,
        transport,
        dict(env),
        chip.get("unified", False),
        memory.get("floor_gib"),
        memory.get("drop_caches", False),
        dict(thermal),
        dict(power),
        dict(multi_env),
        max_ranks,
        sku,
        float(mem_gib) if mem_gib is not None else None,
        numa,
        dict(nvme),
        dict(roofline),
    )


def probe_host() -> dict | None:
    """Detect local GPU architecture(s) and count: CUDA via nvidia-smi, HIP via rocminfo/sysfs, or Apple Metal."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            arches = [
                int(p[0]) * 10 + int(p[1])
                for line in out.stdout.splitlines()
                if len(p := line.strip().split(".")) == 2 and all(x.isdigit() for x in p)
            ]
            if arches:
                return {"backend": "cuda", "arches": arches, "count": len(arches)}
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        out = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            gfx = [m[1] for m in GFX_NAME.finditer(out.stdout)]
            if gfx:
                return {"backend": "hip", "arches": gfx, "count": len(gfx)}
    except (OSError, subprocess.TimeoutExpired):
        pass
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return {"backend": "metal", "arches": ["apple"], "count": 1}
    return None


def matches_caps(hw: Hardware, caps: dict) -> bool:
    """Whether a built binary's capabilities --json matches this hardware profile's arch."""
    if isinstance(hw.arch, int):
        return hw.arch in caps.get("kernel_sms", [])
    if isinstance(hw.arch, str) and hw.arch.startswith("gfx"):
        return hw.arch in caps.get("kernel_gfx", [])
    if hw.arch == "apple":
        return "metal" in caps.get("backends", [])
    return False


def select(
    candidates: tuple[str, ...],
    requested: str | None = None,
    directory: Path = HARDWARE_DIR,
    probe=None,
    caps: dict | None = None,
    ranks: int | None = None,
) -> Hardware:
    """Pick one hardware profile from candidates: explicit --hardware, single target, host probe, or binary caps."""
    if requested is not None:
        if requested not in candidates:
            raise ManifestError(
                f"--hardware {requested} is not in this recipe's hardware profiles ({', '.join(candidates)})"
            )
        return load(requested, directory)
    if len(candidates) == 1:
        return load(candidates[0], directory)
    loaded = [load(name, directory) for name in candidates]
    host = (probe_host if probe is None else probe)()
    matched = [hw for hw in loaded if hw.arch in host["arches"]] if host else []
    if not matched and caps is not None:
        matched = [hw for hw in loaded if matches_caps(hw, caps)]
    if len(matched) > 1:
        want = ranks or (host["count"] if host else None)
        if want is not None:
            exact = [hw for hw in matched if hw.ranks == want]
            ranged = [hw for hw in matched if hw.ranks <= want <= (hw.max_ranks or hw.ranks)]
            matched = exact or ranged or matched
    if len(matched) == 1:
        return matched[0]
    why = f"matched {', '.join(h.name for h in matched)}" if matched else "no candidate matches this host"
    raise ManifestError(f"cannot pick one hardware profile from {', '.join(candidates)} ({why}); pass --hardware NAME")
