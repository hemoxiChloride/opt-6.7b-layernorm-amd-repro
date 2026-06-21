# CLAUDE.md — OPT-6.7B LayerNorm+Linear AMD Repro
## Runara AI | Team 2 | Hemakshi Chitte
## Session Date: 2026-06-21

---

## 0. READ THIS FIRST

You are **independently reproducing** PAG's claimed **1.33× speedup** for a
fused LayerNorm+Linear kernel on AMD MI300X hardware.

- Model:      OPT-6.7B
- Layer:      Attention projection (h=4096)
- Precision:  FP16
- Batch size: 32
- Mode:       Single-op micro-benchmark (no inference engine, no generate)
- Claim:      Unfused eager LayerNorm+Linear → fused kernel = 1.33× faster

**Source repo (read-only reference, do NOT edit in place):**
`https://github.com/Runaraai/opteam-layernorm-amd`

Clone it into `reference/opteam-layernorm-amd` at a pinned commit hash
(record the hash in DECISIONS.md). Treat every file inside `reference/` as
immutable. All patches, benchmarks, and analysis live in this repo.

---

## 1. TEAM CONTEXT

This is **Runara Team 2 / Hemakshi Chitte**.
This workstream runs in parallel to (not replacing) the gpt-oss-120b-dgx-spark
workstream. The two workstreams share no code; do not conflate them.

---

## 2. WORKFLOW RULES — NON-NEGOTIABLE

**Strict one-step-at-a-time.** Do not run ahead of confirmed steps.

1. Complete the current step.
2. Confirm the result (PASS / FAIL / BLOCKED) in DECISIONS.md.
3. Only then proceed to the next step.

If a step fails, fix it before writing new code or running the next step.
Never accumulate failures.

---

## 3. REPOSITORY STRUCTURE

```
opt-6.7b-layernorm-amd-repro/
├── CLAUDE.md                 ← this file (context primer)
├── plan.md                   ← 4-phase reproduction plan
├── DECISIONS.md              ← append-only decision / finding log
├── README.md                 ← project overview
├── requirements.txt          ← Python deps (torch ROCm wheel TBD)
├── .gitignore
│
├── reference/                ← git-cloned PAG repo at pinned commit (read-only)
│   └── opteam-layernorm-amd/ ← do NOT edit anything inside here
│
├── patches/                  ← our minimal patches to PAG code (cp + diff)
│   └── 0001-fp16-casting.patch   ← add FP16 precision to benchmark_single_op()
│
├── scripts/
│   └── repro.sh              ← one-shot: clone ref, apply patch, build, run
│
└── results/
    ├── .gitkeep
    └── *.json                ← benchmark output (gitignored, tracked by .gitkeep)
```

---

## 4. HARDWARE TARGET

RunPod-rented AMD MI300X instance.
ROCm version: **TBD — determine during hardware recon phase.**
Record the exact ROCm version and `rocminfo` output in DECISIONS.md before
running any benchmarks.

---

## 5. WHAT TO MEASURE

Run all four kernel variants (V0 / V1 / V2 / V3) against the unfused baseline.
Do NOT only report V3. RESULTS.md does not state which variant produced the
1.33× figure; reporting all four keeps the comparison honest.

Expected output shape per variant:
```
variant | latency_unfused_ms | latency_fused_ms | speedup
```

Save raw JSON to `results/` (gitignored but present locally for analysis).

---

## 6. KEY FILES IN PAG REPO (do not modify)

| File | Role |
|---|---|
| `src/denominator.cpp` | HIP kernel source — all 4 variants |
| `benchmark.py` | Main benchmark harness |
| `scripts/run_full_benchmark.sh` | Calls benchmark.py with --precision |
| `scripts/run_extended_benchmark.sh` | Extended variant sweep |
| `test_correctness.py` | Numerical correctness tests |
| `RESULTS.md` | PAG's claimed results (no raw JSON) |

---

## 7. KNOWN ISSUES (from Phase 1 analysis — see DECISIONS.md)

- `benchmark.py` is hardcoded FP32; the `--precision` flag crashes as shipped.
- `src/patch_llama.py` is missing from PAG repo; one test will fail.
- RESULTS.md has no raw artifacts — only a hand-written summary table.
- RESULTS.md does not specify which kernel variant produced 1.33×.

All of these are documented in DECISIONS.md with planned mitigations.

---

*This file is the single source of truth for session context.
If anything conflicts with your prior knowledge — this file wins.*
