"""Model exacts interface: quantization, shapes and sharding divisibility rules."""

from __future__ import annotations

from dataclasses import dataclass, field

from .manifest import ManifestError, TopologySpec, refuse_unknown

SHARD_AXES = {"tp", "pp"}
MODALITIES = {"text", "image", "audio", "video"}
PRECISIONS = {"bf16", "fp8", "fp4"}
BOUNDS = {"compute", "dram", "l2"}
MIN_LONG_CONTEXT = 262144
PREFERRED_LONG_CONTEXT = 1048576
SHAPE_KEYS = ("layers", "hidden", "q_heads", "kv_heads", "gdn_value_heads", "gdn_key_heads", "experts", "vocab")


@dataclass(frozen=True)
class FamilySpec:
    """One kernel family's per-token compute and/or memory cost for roofline attribution."""

    name: str
    label: str
    flops_per_tok_gflop: float | None = None
    bytes_per_tok_mb: float | None = None
    precision: str | None = None
    bound: str | None = None


@dataclass(frozen=True)
class ModelRoofline:
    """Per-token compute and memory costs for run-level and per-family roofline reporting."""

    prefill_bf16_gflops_per_tok: float | None = None
    prefill_fp8_gflops_per_tok: float | None = None
    prefill_fp4_gflops_per_tok: float | None = None
    decode_active_bytes_gb: float | None = None
    families: dict[str, FamilySpec] = field(default_factory=dict)

    def prefill_gflops(self) -> dict[str, float]:
        """Per-precision prefill GFLOP/tok; derives from families when top-level prefill_* fields are omitted."""
        explicit = {
            p: v
            for p, v in (
                ("bf16", self.prefill_bf16_gflops_per_tok),
                ("fp8", self.prefill_fp8_gflops_per_tok),
                ("fp4", self.prefill_fp4_gflops_per_tok),
            )
            if v is not None
        }
        if explicit:
            return explicit
        totals: dict[str, float] = {}
        for fam in self.families.values():
            if fam.flops_per_tok_gflop is not None:
                prec = fam.precision or "bf16"
                totals[prec] = totals.get(prec, 0.0) + fam.flops_per_tok_gflop
        return totals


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
    modalities: tuple[str, ...] = ("text",)
    max_context: int | None = None
    rope_scaling: str | None = None
    shapes: dict[str, int] = field(default_factory=dict)
    sharding: ShardingSpec = field(default_factory=ShardingSpec)
    roofline: ModelRoofline | None = None

    @property
    def has_vision(self) -> bool:
        return "image" in self.modalities

    @property
    def target_context(self) -> int | None:
        """Preferred per-stream context: 1M where supported, else at least 256K when the model reaches it."""
        if self.max_context is None:
            return None
        if self.max_context >= PREFERRED_LONG_CONTEXT:
            return PREFERRED_LONG_CONTEXT
        if self.max_context >= MIN_LONG_CONTEXT:
            return MIN_LONG_CONTEXT
        return self.max_context

    @property
    def long_context_probes(self) -> tuple[int, ...]:
        """Long-context probe lengths: 256K, plus 1M when the model supports it."""
        if self.max_context is None or self.max_context < MIN_LONG_CONTEXT:
            return ()
        if self.max_context >= PREFERRED_LONG_CONTEXT:
            return (MIN_LONG_CONTEXT, PREFERRED_LONG_CONTEXT)
        return (MIN_LONG_CONTEXT,)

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
    modalities = _modalities(table.get("modalities"), where)
    max_context = table.get("max_context")
    if max_context is not None and (type(max_context) is not int or max_context < 1):
        raise ManifestError(f"{where}: max_context must be a positive whole number")
    rope_scaling = table.get("rope_scaling")
    if rope_scaling is not None and (not isinstance(rope_scaling, str) or not rope_scaling):
        raise ManifestError(f"{where}: rope_scaling must be a non-empty string")
    shapes: dict[str, int] = {}
    for key in SHAPE_KEYS:
        if key in table:
            val = table[key]
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ManifestError(f"{where}: {key} must be a positive whole number")
            shapes[key] = val
    sharding = _sharding(table.get("sharding", {}), shapes, f"{where}.sharding")
    roofline = _roofline(table["roofline"], f"{where}.roofline") if "roofline" in table else None
    return ModelExacts(
        quant,
        params.get("params_b"),
        params.get("active_params_b"),
        modalities,
        max_context,
        rope_scaling,
        shapes,
        sharding,
        roofline,
    )


def _modalities(value: object, where: str) -> tuple[str, ...]:
    if value is None:
        return ("text",)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(v, str) and v in MODALITIES for v in value)
        or len(set(value)) != len(value)
        or "text" not in value
    ):
        allowed = ", ".join(sorted(MODALITIES))
        raise ManifestError(f"{where}: modalities must be a distinct list containing 'text' from: {allowed}")
    return tuple(value)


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


def _pos_float(table: dict, key: str, where: str) -> float | None:
    if key not in table:
        return None
    val = table[key]
    if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
        raise ManifestError(f"{where}: {key} must be a positive number")
    return float(val)


def _roofline(table: object, where: str) -> ModelRoofline:
    if not isinstance(table, dict):
        raise ManifestError(f"{where}: must be a table")
    refuse_unknown(table, "model_roofline", where)
    prec_vals = {
        "bf16": _pos_float(table, "prefill_bf16_gflops_per_tok", where),
        "fp8": _pos_float(table, "prefill_fp8_gflops_per_tok", where),
        "fp4": _pos_float(table, "prefill_fp4_gflops_per_tok", where),
    }
    generic = _pos_float(table, "prefill_gflops_per_tok", where)
    if generic is not None:
        prec = table.get("prefill_precision", "bf16")
        if not isinstance(prec, str) or prec not in PRECISIONS:
            raise ManifestError(f"{where}: prefill_precision must be one of {', '.join(sorted(PRECISIONS))}")
        if prec_vals[prec] is not None:
            raise ManifestError(f"{where}: set either prefill_gflops_per_tok or prefill_{prec}_gflops_per_tok")
        prec_vals[prec] = generic
    elif "prefill_precision" in table:
        raise ManifestError(f"{where}: prefill_precision requires prefill_gflops_per_tok")
    decode_gb = _pos_float(table, "decode_active_bytes_gb", where)
    raw_fams = table.get("families", {})
    if not isinstance(raw_fams, dict):
        raise ManifestError(f"{where}.families: must be a table")
    families: dict[str, FamilySpec] = {}
    for name, item in raw_fams.items():
        fwhere = f"{where}.families.{name}"
        if not isinstance(item, dict):
            raise ManifestError(f"{fwhere}: must be a table")
        refuse_unknown(item, "roofline_family", fwhere)
        label = item.get("label", name)
        if not isinstance(label, str) or not label:
            raise ManifestError(f"{fwhere}: label must be a non-empty string")
        flops = _pos_float(item, "flops_per_tok_gflop", fwhere)
        mem = _pos_float(item, "bytes_per_tok_mb", fwhere)
        if flops is None and mem is None:
            raise ManifestError(f"{fwhere}: set flops_per_tok_gflop and/or bytes_per_tok_mb")
        prec = item.get("precision")
        if prec is not None and (not isinstance(prec, str) or prec not in PRECISIONS):
            raise ManifestError(f"{fwhere}: precision must be one of {', '.join(sorted(PRECISIONS))}")
        bound = item.get("bound")
        if bound is not None and (not isinstance(bound, str) or bound not in BOUNDS):
            raise ManifestError(f"{fwhere}: bound must be one of {', '.join(sorted(BOUNDS))}")
        families[name] = FamilySpec(name, label, flops, mem, prec, bound)
    if not any(prec_vals.values()) and decode_gb is None and not families:
        raise ManifestError(f"{where}: set prefill FLOPs, decode_active_bytes_gb or families")
    return ModelRoofline(prec_vals["bf16"], prec_vals["fp8"], prec_vals["fp4"], decode_gb, families)
