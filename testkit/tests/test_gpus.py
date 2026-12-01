import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tensorfold_testkit import gpus, soak

GIB = 1 << 30
# rocm-smi --showmeminfo vram --showtemp --showmaxpower --json as ROCm 7.2's prints it for a desktop with one
# discrete card and the CPU's integrated GPU: values are strings, and a sensor or cap it cannot read is left out.
ROCM_SMI = {
    "card0": {
        "Temperature (Sensor edge) (C)": "43.0",
        "Temperature (Sensor junction) (C)": "46.0",
        "Temperature (Sensor memory) (C)": "52.0",
        "Max Graphics Package Power (W)": "300.0",
        "VRAM Total Memory (B)": "34342961152",
        "VRAM Total Used Memory (B)": "8589934592",
    },
    "card1": {
        "Temperature (Sensor edge) (C)": "41.0",
        "VRAM Total Memory (B)": "536870912",
        "VRAM Total Used Memory (B)": "104857600",
    },
}


def card(root: Path, n: int, vendor: str, files: dict[str, str]) -> None:
    dev = root / f"class/drm/card{n}/device"
    for name, text in {"vendor": vendor, **files}.items():
        (dev / name).parent.mkdir(parents=True, exist_ok=True)
        (dev / name).write_text(text + "\n")


def amd(root: Path, n: int, vram_gib: float, used_gib: float, junction_c: int, cap_w: int | None) -> None:
    """An AMD card as amdgpu shows it, its render node beside it and a KFD topology node naming that render node."""
    files = {"mem_info_vram_total": str(int(vram_gib * GIB)), "mem_info_vram_used": str(int(used_gib * GIB))}
    files |= {f"hwmon/hwmon{n}/temp2_input": str(junction_c * 1000), f"hwmon/hwmon{n}/temp2_label": "junction"}
    files |= {f"hwmon/hwmon{n}/power1_cap": str(cap_w * 1000000)} if cap_w else {}
    card(root, n, "0x1002", files)
    (root / f"class/drm/renderD{128 + n}").mkdir(parents=True)
    (root / f"class/drm/renderD{128 + n}/device").symlink_to(root / f"class/drm/card{n}/device")
    node = root / f"class/kfd/kfd/topology/nodes/{n + 1}"
    node.mkdir(parents=True)
    (node / "properties").write_text(f"cpu_cores_count 0\nsimd_count 128\ndrm_render_minor {128 + n}\n")


def desktop(root: Path) -> None:
    """KFD's CPU node 0, the CPU's integrated GPU as card0 (512 MiB carve-out) and two 32 GiB discrete cards."""
    node = root / "class/kfd/kfd/topology/nodes/0"
    node.mkdir(parents=True)
    (node / "properties").write_text("cpu_cores_count 16\nsimd_count 0\ndrm_render_minor 0\n")
    amd(root, 0, 0.5, 0.1, 45, None)
    amd(root, 1, 32, 8, 71, 300)
    amd(root, 2, 32, 30, 60, 250)


class AmdSysfs(unittest.TestCase):
    def test_the_meter_reads_the_emptiest_hottest_tightest_discrete_card_where_nvidia_smi_says_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop(root)
            card(root, 3, "0x10de", {"mem_info_vram_total": str(80 * GIB), "mem_info_vram_used": "0"})
            with mock.patch.object(gpus, "nvidia_smi", return_value=[]), mock.patch.dict("os.environ", clear=True):
                got = soak.meter(False, root)()
        # the integrated GPU's 0.4 GiB free would sit under any floor: it is not a card a server runs on
        self.assertEqual(got, {"free_gib": 2.0, "temp_c": 71.0, "power_limit_w": 250.0})

    def test_hip_visible_devices_picks_the_cards_by_hip_ordinal(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gpus, "nvidia_smi", return_value=[]):
            root = Path(tmp)
            desktop(root)
            # HIP's ordinals count the integrated GPU: 0 is it, 1 and 2 the discrete cards
            self.assertEqual(
                soak.meter(False, root, visible="1")(), {"free_gib": 24.0, "temp_c": 71.0, "power_limit_w": 300.0}
            )
            self.assertEqual(soak.meter(False, root, visible="2,1")()["free_gib"], 2.0)
            with mock.patch.dict("os.environ", {"HIP_VISIBLE_DEVICES": "1"}):
                self.assertEqual(soak.meter(False, root)()["free_gib"], 24.0)
            # not ordinals (a UUID): the discrete cards, as when unset
            self.assertEqual(soak.meter(False, root, visible="GPU-4c3a")()["free_gib"], 2.0)

    def test_a_node_with_no_gpu_says_none(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(gpus, "nvidia_smi", return_value=[]),
            mock.patch.object(gpus, "rocm_smi", return_value=[]),
        ):
            got = soak.meter(False, Path(tmp))()
        self.assertEqual(got, {"free_gib": None, "temp_c": None, "power_limit_w": None})


class RocmSmi(unittest.TestCase):
    def test_rocm_smi_is_asked_for_the_power_cap_and_read_by_the_words_in_its_keys(self):
        with mock.patch.object(gpus, "_run", return_value=json.dumps(ROCM_SMI)) as run:
            rows = gpus.rocm_smi()
        argv = run.call_args.args[0]
        self.assertIn("--showmaxpower", argv)
        self.assertNotIn("--showpower", argv)
        self.assertEqual(rows, [[8192.0, 32752.0, 46.0, 300.0], [100.0, 512.0, 41.0, None]])
        with mock.patch.object(gpus, "_run", return_value="not json"):
            self.assertEqual(gpus.rocm_smi(), [])

    def test_the_rocm_smi_fallback_meters_the_discrete_card(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(gpus, "nvidia_smi", return_value=[]),
            mock.patch.object(gpus, "_run", return_value=json.dumps(ROCM_SMI)),
        ):
            got = soak.meter(False, Path(tmp))()
        self.assertEqual(got, {"free_gib": 23.98, "temp_c": 46.0, "power_limit_w": 300.0})


class MachineInfo(unittest.TestCase):
    def test_parses_nvidia_sku_power_cap_and_topology(self):
        sku = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        smi = f"{sku}, 600.00\n{sku}, 550.00\n"
        topo = "\t\x1b[4mGPU0\tGPU1\tCPU Affinity\x1b[0m\nGPU0\t X \tNODE\t0-23\nGPU1\tNODE\t X \t0-23\n"
        with mock.patch.object(gpus, "_run", side_effect=[smi, topo]), mock.patch.dict("os.environ", clear=True):
            info = gpus.machine_info()
        self.assertEqual(info["gpu_sku"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")
        self.assertEqual(info["gpu_count"], 2)
        self.assertEqual(info["power_cap_w"], 550.0)
        self.assertEqual(info["card_topology"], "NODE")


if __name__ == "__main__":
    unittest.main()
