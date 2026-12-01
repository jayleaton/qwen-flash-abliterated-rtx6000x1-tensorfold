"""Model exacts interface: quantization, shapes and sharding divisibility rules."""

from __future__ import annotations

from dataclasses import dataclass, field

from .manifest import ManifestError, TopologySpec, refuse_unknown

SHARD_AXES = {"tp", "pp"}
SHAPE_KEYS = ("layers", "hidden", "q_heads", "kv_heads", "gdn_value_heads", "gdn_key_heads", "experts", "vocab")


@dataclass(frozen=True)
class ShardingSpec:
    """What divides by TP/PP, what replicates across uneven cuts, what splits unevenly and head padding."""

    divisible_by: dict[str, str] = field(default_factory=dict)
    replicate: tuple[str, ...] = ()
    uneven: tuple[str, ...] = ()
    pad_multiple: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelExacts:
    """The model's fixed facts: quantization, sizes, shapes and how each dimension shards."""

    quant: str
    params_b: float | None = None
    active_params_b: float | None = None
    shapes: dict[str, int] = field(default_factory=dict)
    sharding: ShardingSpec = field(default_factory=ShardingSpec)

    def validate_topology(self, topology: TopologySpec) -> list[str]:
        """Return each sharding divisibility violation against topology's declared TP/PP degrees."""
        problems: list[str] = []
        for dim, axis in sorted(self.sharding.divisible_by.items()):
            size = self.shapes[dim]
            degrees = topology.tp if axis == "tp" else topology.pp
            for degree in degrees:
                if size % degree != 0:
                    problems.append(f"[model] {dim} ({size}) is not divisible by {axis}={degree}")
        return problems


def load(table: dict, where: str) -> ModelExacts:
    """Parse and validate a [model] table from recipe.toml."""
    refuse_unknown(table, "model", where)
    quant = table.get("quant")
    if not isinstance(quant, str) or not quant:
        raise ManifestError(f"{where}: quant must be a non-empty string")
    params = {}
    for key in ("params_b", "active_params_b"):
        if key in table:
            val = table[key]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
                raise ManifestError(f"{where}: {key} must be a positive number")
            params[key] = float(val)
    shapes: dict[str, int] = {}
    for key in SHAPE_KEYS:
        if key in table:
            val = table[key]
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ManifestError(f"{where}: {key} must be a positive whole number")
            shapes[key] = val
    sharding = _sharding(table.get("sharding", {}), shapes, f"{where}.sharding")
    return ModelExacts(quant, params.get("params_b"), params.get("active_params_b"), shapes, sharding)


def _sharding(table: object, shapes: dict[str, int], where: str) -> ShardingSpec:
    if not isinstance(table, dict):
        raise ManifestError(f"{where}: must be a table")
    refuse_unknown(table, "sharding", where)
    div = table.get("divisible_by", {})
    if not isinstance(div, dict) or not all(isinstance(k, str) and v in SHARD_AXES for k, v in div.items()):
        raise ManifestError(f"{where}: divisible_by maps shape names to 'tp' or 'pp'")
    for dim in div:
        if dim not in shapes:
            raise ManifestError(f"{where}: divisible_by names {dim}, which [model] does not set")
    lists = {}
    for key in ("replicate", "uneven"):
        items = table.get(key, [])
        if not isinstance(items, list) or not all(isinstance(i, str) and i for i in items):
            raise ManifestError(f"{where}: {key} must be a list of shape names")
        if missing := [i for i in items if i not in shapes]:
            raise ManifestError(f"{where}: {key} names {', '.join(missing)}, which [model] does not set")
        lists[key] = tuple(items)
    pad = table.get("pad_multiple", {})
    if not isinstance(pad, dict) or not all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 1 for k, v in pad.items()
    ):
        raise ManifestError(f"{where}: pad_multiple maps shape names to positive whole numbers")
    if missing := [k for k in pad if k not in shapes]:
        raise ManifestError(f"{where}: pad_multiple names {', '.join(missing)}, which [model] does not set")
    return ShardingSpec(dict(div), lists["replicate"], lists["uneven"], dict(pad))
