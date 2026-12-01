# Hardware profiles

A hardware profile holds the facts every recipe on that hardware shares, so a recipe on hardware another recipe
already uses supplies nothing for it. A recipe names one or more with `[hardware] profiles = [...]` (or `profile`),
which reads `hardware/NAME.toml`, or an `[engine.NAME] hardware` for the profiles on that engine:
[`rtx6000`](rtx6000.toml), [`rtx6000x1`](rtx6000x1.toml), [`rtx6000x2`](rtx6000x2.toml),
[`rtx6000x3`](rtx6000x3.toml), [`gb10`](gb10.toml), [`gb10x1`](gb10x1.toml), [`gb10x2`](gb10x2.toml),
[`r9700`](r9700.toml), [`r9700x1`](r9700x1.toml), [`rtx5070tix1`](rtx5070tix1.toml) and
[`apple-silicon`](apple-silicon.toml).

```toml
[chip]
arch = 120            # CUDA compute capability as an integer, or the HIP or Metal architecture as a string
gpu = "sm_120"        # the engine's build target: -Dgpu on CUDA, -Dhip-arch on HIP, -Dcpu on Metal
ranks = 1             # minimum devices a served model spans
max_ranks = 8         # optional upper bound when one profile scales across TP/PP degrees
sku = "RTX PRO 6000 Blackwell" # optional display SKU fallback for receipts
memory_gib = 96       # optional per-device memory in GiB
unified = false       # host and device share memory

[comm]
transport = "pcie-p2p" # pcie-p2p, nvlink, roce or none
numa = "same-node"     # optional NUMA placement hint: same-node or any
# Names only. Values that identify a machine (interfaces, devices, GIDs) are read on the node at launch, never
# written into a repo or a receipt: "@name" asks the node for it.
# env applies at every rank count; multi_card_env applies only when ranks > 1 (e.g. NCCL_P2P_LEVEL=SYS,
# measured +13% prefill at TP=2 on 2x RTX PRO 6000 over PCIe Gen5 x16 on one NUMA node).
multi_card_env = { NCCL_P2P_LEVEL = "SYS" }

[memory]
floor_gib = 4.0       # soak fails below this much free memory: host MemAvailable when unified, else the emptiest card
gate_gib = "by-recipe"
drop_caches = true    # drop the page cache before each bench arm and soak, where permitted

[nvme]
path = "prompt-cache" # default NVMe folder for prompt-state offload (--prompt-cache-disk; overridable with --nvme-path)
capacity_gib = 128    # disk capacity budget (--spill-gib and --learn-gib)
min_free_gib = 32     # minimum disk space left free (--learn-min-free-gib)
daily_gib = 512       # daily write cap (--learn-daily-gib)
ram_cache_gib = 32    # default host RAM prompt-cache tier (--prompt-cache-gib)
read_gbps = 2.5       # measured NVMe sequential read throughput in GB/s

[roofline]
# Populated ONLY by `recipe roofline-probe --write hardware/NAME.toml` — never copy numbers from vendor spec sheets.
source = "measured"
receipt = "receipts/roofline-rtx6000.json"
fp4_tflops = 2015.0   # measured FP4 Tensor Core GEMM ceiling (per card)
fp8_tflops = 1007.0   # measured FP8 Tensor Core GEMM ceiling (per card)
bf16_tflops = 504.0   # measured BF16 Tensor Core GEMM ceiling (per card)
dram_gbps = 1790.0    # measured streaming DRAM read bandwidth (per card)
l2_gbps = 6200.0      # measured streaming L2 read bandwidth (per card)

[thermal]
pause_c = 92          # work pauses
resume_c = 86         # work resumes
hard_c = 93           # the run stops when this holds for hard_hold_s
hard_hold_s = 30

[power]
limit_w = 600         # each card's power limit
clock_max_mhz = 2100  # the GPU clock cap

[bench]
note = "numbers from here do not predict a different card; ask for a run on it"
```

Rules:

- One file a hardware class (chip, count and interconnect), named for it, such as `rtx6000x2.toml`.
- Only facts of the hardware. Model switches stay in the recipe's profiles.
- No host names, addresses, ports, serials or credentials: `recipe publish-check` scans these files too.

| `@name` | Read on the node as |
| --- | --- |
| `@rdma-netdev` | the first up netdev (by name) with an RDMA device whose port holds a RoCE v2 IPv4 GID |
| `@roce-v2-gid` | that GID's index |
| `@rdma-devices` | every such RDMA device with a RoCE v2 GID at that index, comma-separated: a Spark's twin PCIe link is a second rail |

A name already set in the environment keeps its value, so a node pins its own; `recipe serve --dry-run` prints the
`@name` unread.
