"""recipe check: rules C1 to C9 over a recipe's modes, switches, profiles and arms (KIT-SPEC section 4)."""

from __future__ import annotations

import datetime
from dataclasses import dataclass

from .manifest import ManifestError, TopologySpec
from .profiles import APPLIES, KINDS, Plan, parse_date, resolve, topology_degrees, topology_kind

# C1: the fields each row kind needs, and the ones it may not carry.
NEEDS = {
    "mode": {"slot", "value", "applies", "sets", "receipt", "expires"},
    "product": {"name", "kind", "reason", "doc", "hardware"},
    "experiment": {"name", "kind", "owner", "decides", "added", "expires"},
}
FORBIDS = {"product": {"owner", "decides", "added", "expires"}, "experiment": {"reason", "doc", "hardware"}}
MAX_EXPERIMENT_DAYS = 90
STANDARD_PROFILES = {"default", "beta"}


@dataclass(frozen=True)
class Finding:
    rule: str
    row: str
    message: str

    def __str__(self) -> str:
        return f"{self.rule} {self.row}: {self.message}"


def check(
    plan: Plan,
    hardware_names: set[str],
    today: datetime.date,
    engine_names: dict[str, str | None] | None = None,
    version: str | None = None,
    engine: str | None = None,
    topology: TopologySpec | None = None,
    hardware_profiles: set[str] | None = None,
    model_exacts: object = None,
    ships: tuple[str, ...] = (),
    schema: int = 1,
    capabilities: dict[str, dict] | None = None,
    model_type: str | None = None,
    hashes_prompts: dict | None = None,
    nvme_hardware: set[str] | None = None,
    readme_path=None,
) -> list[Finding]:
    """Every finding; engine_names (name -> retire release) enables C8 against the pinned tree, for the names set
    on that engine's profiles and arms when engine is given (every name otherwise)."""
    found: list[Finding] = []
    add = lambda rule, row, message: found.append(Finding(rule, row, message))  # noqa: E731
    for key, mode in plan.modes.items():
        row = f"[[mode]] {key[0]} = {key[1]}"
        missing = NEEDS["mode"] - {k for k, v in mode.fields.items() if v not in ("", None, {})}
        if missing:
            add("C1", row, f"needs {', '.join(sorted(missing))}")
        if mode.applies and mode.applies not in APPLIES:
            add("C1", row, f"applies must be one of {', '.join(sorted(APPLIES))}")
        if "expires" in mode.fields and _date(mode.fields["expires"], row, add) < today:
            add("C3", row, f"expired on {mode.fields['expires']}")
        if mode.fields.get("exact") is False:
            add("C9", row, "is marked exact = false")
    for name, switch in plan.switches.items():
        row = f"[[switch]] {name}"
        if switch.kind not in KINDS:
            add("C1", row, f"kind must be one of {', '.join(sorted(KINDS))}")
            continue
        present = {k for k, v in switch.fields.items() if v not in ("", None, [])}
        if NEEDS[switch.kind] - present:
            add("C1", row, f"a {switch.kind} row needs {', '.join(sorted(NEEDS[switch.kind] - present))}")
        if FORBIDS[switch.kind] & set(switch.fields):
            add(
                "C1",
                row,
                f"a {switch.kind} row may not carry {', '.join(sorted(FORBIDS[switch.kind] & set(switch.fields)))}",
            )
        if switch.kind == "experiment" and {"added", "expires"} <= present:
            added, expires = _date(switch.fields["added"], row, add), _date(switch.fields["expires"], row, add)
            if expires < today:
                add("C3", row, f"expired on {expires}")
            if (expires - added).days > MAX_EXPERIMENT_DAYS:
                add("C4", row, f"runs {(expires - added).days} days; an experiment may run {MAX_EXPERIMENT_DAYS}")
        if switch.kind == "experiment" and not (switch.fields.get("owner") and switch.fields.get("decides")):
            add("C4", row, "an experiment needs an owner and what decides it")
        if switch.fields.get("exact") is False:
            add("C9", row, "is marked exact = false")
    if "beta" in ships:
        add("C10", "[recipe] ships", "beta is for early unshipped work and may not be shipped")
    if schema >= 2:
        if "default" not in plan.profiles:
            add("C10", "[profile]", "v2 recipes must define [profile.default]")
        if ships and ships != ("default",):
            add("C10", "[recipe] ships", "v2 recipes ship only ['default']")
        for extra in sorted(set(plan.profiles) - STANDARD_PROFILES):
            add(
                "C10",
                f"[profile.{extra}]",
                "v2 recipes keep only default and optional beta; put experiments in expiring [arm.*] tables",
            )
    if model_exacts is not None and topology is not None:
        for problem in model_exacts.validate_topology(topology):
            add("C6", "[model]", problem)
    if model_exacts is not None and getattr(model_exacts, "has_vision", False):
        if "default" in plan.profiles:
            default_res = resolve(plan, "default")
            if default_res.flags.get("vision") is False:
                add("C11", "[profile.default]", "model declares image modality; default must serve image input")
            for hw_name in sorted(default_res.on):
                if resolve(plan, "default", hw_name=hw_name).flags.get("vision") is False:
                    add(
                        "C11",
                        f"[profile.default.on.{hw_name}]",
                        "model declares image modality; default must serve image input",
                    )
        if capabilities:
            from .compat import vision_problem

            for eng_name, caps in sorted(capabilities.items()):
                if why := vision_problem(caps, model_type or ""):
                    add("C11", f"[engine.{eng_name}]", why)
        if hashes_prompts is not None and not any(
            isinstance(p, dict) and (p.get("kind") == "image" or "image" in p) for p in hashes_prompts.values()
        ):
            add("C11", "[gates] hashes", "model declares image modality, but gates/hashes.json has no image prompt")
    target_ctx = getattr(model_exacts, "target_context", None) if model_exacts is not None else None
    if schema >= 2 and target_ctx is not None and target_ctx >= 262144 and "default" in plan.profiles:
        default_base = resolve(plan, "default")
        checks_ctx = [("[profile.default]", default_base, None)] + [
            (f"[profile.default.on.{h}]", resolve(plan, "default", hw_name=h), h) for h in sorted(default_base.on)
        ]
        for label, prof, hw_key in checks_ctx:
            if prof.context is None or prof.context < target_ctx:
                add(
                    "C12",
                    label,
                    f"context {prof.context} is below the model's {target_ctx}-token long-context default (>= 262144)",
                )
            has_nvme = prof.flags.get("prompt-cache-disk") not in (None, False) or (
                nvme_hardware is not None and ((hw_key in nvme_hardware) if hw_key else bool(nvme_hardware))
            )
            if not has_nvme:
                add(
                    "C12",
                    label,
                    "long-context default requires NVMe offload (hardware [nvme] or flags.prompt-cache-disk)",
                )
    if readme_path is not None:
        from .results import check_readme_roofline

        if roof_err := check_readme_roofline(readme_path):
            add("C13", "README.md", roof_err)
    used_modes, used_switches = set(), set()
    for name in plan.profiles:
        try:
            base = resolve(plan, name)
        except ManifestError as err:
            add("C1", f"[profile.{name}]", str(err))
            continue
        variants = [(f"[profile.{name}]", base)]
        for hw_name in base.on:
            if hardware_profiles is not None and hw_name not in hardware_profiles:
                add("C1", f"[profile.{name}.on.{hw_name}]", f"{hw_name} is not in this recipe's hardware profiles")
            variants.append((f"[profile.{name}.on.{hw_name}]", resolve(plan, name, hw_name=hw_name)))
        for label, profile in variants:
            kind = topology_kind(profile) if profile.topology is not None else None
            if profile.topology is not None and topology is not None:
                tp, pp = topology_degrees(profile.topology)
                if not topology.supports(tp, pp):
                    add("C6", label, f"topology tp={tp} pp={pp} is outside [topology] ({topology.describe()})")
            for slot, value in profile.mode.items():
                used_modes.add((slot, value))
                mode = plan.modes.get((slot, value))
                if mode is None:
                    add("C6", label, f"mode {slot} = {value} has no [[mode]] row")
                elif kind and mode.applies not in ("any", kind):
                    add("C6", label, f"mode {slot} = {value} applies to {mode.applies}, not {kind}")
            for setting in profile.settings:
                used_switches.add(setting)
                switch = plan.switches.get(setting)
                if switch is None:
                    add("C2", label, f"{setting} has no [[switch]] row")
                elif switch.kind == "experiment":
                    add("C5", label, f"sets experiment {setting}; only an [arm.*] may")
                if setting in hardware_names:
                    add("C2", label, f"{setting} is the hardware profile's")
    for name, arm in plan.arms.items():
        if arm.base not in plan.profiles:
            add("C1", f"[arm.{name}]", f"base {arm.base} is not a profile")
        for setting in arm.experiments:
            used_switches.add(setting)
            switch = plan.switches.get(setting)
            if switch is None:
                add("C2", f"[arm.{name}]", f"{setting} has no [[switch]] row")
            elif switch.kind != "experiment":
                add("C2", f"[arm.{name}]", f"{setting} is a {switch.kind} switch; an arm adds experiments")
    for key in plan.modes.keys() - used_modes:
        add("C7", f"[[mode]] {key[0]} = {key[1]}", "is set by no profile")
    for name in plan.switches.keys() - used_switches:
        add("C7", f"[[switch]] {name}", "is set by no profile and no arm")
    if engine_names is not None:
        names = {n for mode in plan.modes.values() for n in mode.sets} | set(plan.switches)
        if engine is not None:
            names = set_on(plan, engine)
        for name in sorted(names):
            if name not in engine_names:
                add("C8", name, "the pinned engine does not read it")
            elif engine_names[name] and version and _release(engine_names[name]) <= _release(version):
                add("C8", name, f"retired in {engine_names[name]}, at or before the pinned {version}")
    return found


def set_on(plan: Plan, engine: str) -> set[str]:
    """The env names the profiles and arms on one engine set: their settings, their modes' and the arms' switches."""
    names: set[str] = set()
    on = {name for name in plan.profiles if _engine(plan, name) == engine}
    for name in on:
        base = resolve(plan, name)
        for profile in [base, *(resolve(plan, name, hw_name=h) for h in base.on)]:
            names |= set(profile.settings)
            modes = [plan.modes.get(key) for key in profile.mode.items()]
            names |= {n for mode in modes if mode for n in mode.sets}
    return names | {n for arm in plan.arms.values() if arm.base in on for n in arm.experiments}


def recipe_extras(recipe) -> dict:
    """Extra context from the recipe's manifest, recorded engine capabilities and gates/hashes.json for check()."""
    import json

    from . import hardware, record

    all_hw = {h for spec in recipe.engines.values() for h in recipe.hardware_for(spec)}
    caps = {
        spec.name: rec["capabilities"]
        for spec in recipe.engines.values()
        if isinstance((rec := record.load(recipe, spec)).get("capabilities"), dict)
    }
    hashes_prompts = None
    if hpath := recipe.data.get("gates", {}).get("hashes"):
        full = recipe.root / hpath
        if full.is_file():
            try:
                hashes_prompts = json.loads(full.read_text()).get("prompts")
            except (OSError, ValueError):
                hashes_prompts = None
    return {
        "owned": {n for h in all_hw for n in hardware.load(h).all_env},
        "kwargs": {
            "topology": recipe.topology,
            "hardware_profiles": all_hw,
            "model_exacts": recipe.model_exacts,
            "ships": recipe.ships,
            "schema": recipe.schema,
            "capabilities": caps or None,
            "model_type": recipe.model_type,
            "hashes_prompts": hashes_prompts,
            "nvme_hardware": {h for h in all_hw if hardware.load(h).nvme},
            "readme_path": readme if (readme := recipe.root / "README.md").is_file() else None,
        },
    }


def _engine(plan: Plan, name: str) -> str | None:
    try:
        return resolve(plan, name).engine
    except ManifestError:
        return None


def _date(value: object, row: str, add) -> datetime.date:
    try:
        return parse_date(value, row)
    except ManifestError as err:
        add("C1", row, str(err))
        return datetime.date.max


def _release(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(".") if part.isdigit())
