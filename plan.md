# Reproduction Plan — PAG LayerNorm+Linear 1.33× Claim
## OPT-6.7B | h=4096 | Batch=32 | FP16 | AMD MI300X

---

## Objective

Independently verify the claim in PAG's RESULTS.md:

> OPT-6.7B attention projection (h=4096, batch=32, FP16), single-op
> benchmark, unfused eager LayerNorm+Linear vs. fused kernel → **1.33×
> speedup**.

This is a standalone micro-benchmark reproduction. No inference engine.
No generate() call. We measure the fused op in isolation, exactly as PAG's
benchmark harness does, and compare our measured speedup against 1.33×.

---

## Source of Truth

PAG's repo: `https://github.com/Runaraai/opteam-layernorm-amd`

Cloned into `reference/opteam-layernorm-amd` at a **pinned commit hash**
(hash recorded in DECISIONS.md at clone time). Treated as immutable ground
truth — no edits inside `reference/`.

---

## Phase 1 — Understand (DONE as of 2026-06-21)

Goal: read PAG's repo thoroughly before touching hardware.

Findings (all documented in DECISIONS.md):
- Identified `benchmark_single_op()` FP32-hardcoding bug.
- Identified missing `src/patch_llama.py`.
- Identified ambiguity in which kernel variant produced 1.33×.
- Identified absence of raw benchmark artifacts in PAG repo.
- Confirmed V3 is labeled "best combined variant" in `denominator.cpp`;
  default assumption is V3 = 1.33×, but we will run all four.

Gate: Phase 1 complete. Proceed only after hardware provisioned (Phase 2).

---

## Phase 2 — Hardware Recon

Goal: provision RunPod MI300X, verify the environment.

Steps:
1. Rent RunPod instance: AMD MI300X, at least 192 GB HBM.
2. Run `rocminfo` and record ROCm version, GPU count, VRAM.
3. Verify `hipcc --version`.
4. Clone PAG repo into `reference/opteam-layernorm-amd` at HEAD, record
   the exact commit hash in DECISIONS.md.
5. Build the HIP extension inside `reference/` AS-IS:
   ```bash
   cd reference/opteam-layernorm-amd
   python setup.py build_ext --inplace
   ```
6. Attempt to run `scripts/run_full_benchmark.sh` AS-IS. Expect crash due
   to `--precision` not being wired to `benchmark_single_op()`.
   Document exact error message in DECISIONS.md.

Gate: GPU visible, ROCm version logged, build attempted, crash confirmed
      (or, if no crash, document and revisit DECISIONS.md D-001).

---

## Phase 3 — Reproduce

Goal: measure all four kernel variants at FP16, batch=32, h=4096.

Steps:
1. Copy PAG's benchmark files to `patches/working_copy/` (do not edit
   `reference/` directly).
2. Apply `patches/0001-fp16-casting.patch` to the working copy:
   - Add `dtype` parameter to `benchmark_single_op()`.
   - Cast input tensors to `torch.float16` when `--precision fp16`.
   - No changes to kernel code or fusion math.
3. Build HIP extension from the patched working copy.
4. Run benchmark for all four variants at FP16, batch=32, h=4096:
   ```bash
   python benchmark.py --single-op --precision fp16 --batch 32 --hidden 4096
   ```
5. Run `test_correctness.py` excluding `test_llama_integration` (missing
   `src/patch_llama.py`):
   ```bash
   python -m pytest test_correctness.py -k "not llama_integration" -v
   ```
6. Save raw JSON results to `results/repro_<date>.json`.

Gate: All non-Llama correctness tests pass. Speedup numbers for all 4
      variants recorded.

---

## Phase 4 — Report

Goal: write a clear, honest verdict on the 1.33× claim.

Deliverables:
- `results/summary.md` — table of measured speedups (V0/V1/V2/V3) vs
  PAG's claimed 1.33×.
- `DECISIONS.md` — final verdict entry dated with the run.
- `README.md` updated with measured results.
- PR / summary sent to team.

Verdict options:
- **CONFIRMED**: V3 (or whichever variant is closest to PAG's) hits
  ≥1.28× (1.33× −5pp tolerance) on our hardware.
- **PARTIAL**: Some variants confirm, others do not; document delta.
- **NOT REPRODUCED**: All variants <1.28×; document gap and hypotheses.

---

## Assumptions and Risks

| Assumption | Risk | Mitigation |
|---|---|---|
| V3 produced PAG's 1.33× | V0/V1/V2 might be the intended variant | Run all four, report all |
| MI300X on RunPod matches PAG's hardware | Different MI300X SKU or driver | Log full rocminfo, note any differences |
| FP16 patch does not change speedup ratio | Casting overhead might shift numbers | Measure with and without explicit casting, report both |
| HIP extension builds cleanly on RunPod ROCm | ROCm version mismatch | Pin ROCm version after hardware recon |
