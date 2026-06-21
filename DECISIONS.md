# DECISIONS.md — Append-Only Decision & Finding Log
## opt-6.7b-layernorm-amd-repro
## Format: [D-NNN] YYYY-MM-DD | Phase | Title

---

> **Append-only.** Never edit or delete an existing entry.
> To supersede a decision, add a new entry that references the old one.

---

## [D-001] 2026-06-21 | Phase 1 | benchmark.py is hardcoded FP32 — no precision parameter

**Finding:**
`benchmark.py`'s `benchmark_single_op()` function hardcodes FP32 throughout.
There is no `dtype` / `precision` parameter on the function. The `argparse`
block only defines `--single-op`, `--e2e`, and `--all`; `--precision` is not
defined.

`scripts/run_full_benchmark.sh` and `scripts/run_extended_benchmark.sh` both
invoke `benchmark.py` with `--precision fp16`. Because argparse does not
recognize `--precision`, both scripts **will crash with `unrecognized arguments`
error** when run AS-IS. This is a confirmed bug in PAG's shipped code.

**Planned mitigation:**
1. Run the scripts AS-IS on hardware first to confirm and document the exact
   error message (Phase 2 gate).
2. Copy benchmark.py to `patches/working_copy/benchmark.py` (do not edit
   `reference/`).
3. Write a minimal patch (`patches/0001-fp16-casting.patch`) that:
   - Adds `--precision {fp16,fp32}` to argparse with default `fp32`.
   - Passes `dtype=torch.float16` (or `torch.float32`) into
     `benchmark_single_op()`.
   - Casts all input tensors inside `benchmark_single_op()` to the specified
     dtype.
   - Makes zero changes to the kernel code, setup.py, or fusion math.
4. Document measured results with the patched version clearly labeled
   "patched-fp16" in result JSON filenames.

**Why not edit PAG's source directly:**
`reference/` is treated as immutable ground truth. Editing it would make our
comparison harder to audit and could introduce unintended behavior changes.

---

## [D-002] 2026-06-21 | Phase 1 | Which kernel variant produced 1.33×? — ambiguous

**Finding:**
PAG's `RESULTS.md` claims a 1.33× speedup for OPT-6.7B attn proj (h=4096,
batch=32, FP16, single-op) but **does not state which kernel variant (V0/V1/
V2/V3) was measured**.

Inside `src/denominator.cpp`, the comments describe the variants as:
- V0: naive baseline
- V1: Welford online variance
- V2: Welford + fused normalize
- V3: Welford + fused normalize + 512 threads (labeled "best combined variant")

**Default assumption:** V3 is the variant that produced 1.33×, because it is
explicitly called "best combined variant" in the source.

**Decision:** We will run and report **all four variants**, not just V3.
- This makes the comparison honest regardless of which variant PAG actually used.
- If V3 achieves ≥1.28×, we consider the claim confirmed with tolerance.
- If only a different variant hits 1.33×, we document that precisely.

---

## [D-003] 2026-06-21 | Phase 1 | RESULTS.md has no raw benchmark artifacts

**Finding:**
`RESULTS.md` contains only a hand-written summary table (speedup numbers,
config labels). There is no raw benchmark JSON, no timing CSV, no profiler
trace, and no hardware spec beyond "MI300X." There is nothing to cross-check
the summary table against other than re-running the benchmark ourselves.

**Implication:**
The 1.33× figure cannot be independently validated from the repo artifacts
alone. This is one reason an independent reproduction on the same hardware
class (MI300X) is warranted.

**Decision:**
We will save our own raw JSON output to `results/` for every run. Our
`results/summary.md` will link to those JSON files so our report is fully
reproducible from artifacts.

---

## [D-004] 2026-06-21 | Phase 1 | src/patch_llama.py is missing from PAG repo

**Finding:**
`test_correctness.py` imports `src/patch_llama.py` in the function
`test_llama_integration()`. This file does not exist anywhere in the PAG repo
(confirmed against the full directory listing, not an upload gap or .gitignore
exclusion). Running `pytest test_correctness.py` AS-IS will fail on that test
with an `ImportError` or `ModuleNotFoundError`.

**Scope:**
This test is about patching LLaMA, not OPT-6.7B. It is irrelevant to our
reproduction target. The other correctness tests (numerical equivalence of the
fused kernel vs. unfused eager) do not depend on `patch_llama.py`.

**Decision:**
Exclude `test_llama_integration` explicitly when running correctness tests:
```bash
python -m pytest test_correctness.py -k "not llama_integration" -v
```
Document the exclusion in every test run entry in this file. Do not attempt
to create a stub `patch_llama.py` — that would silently mask a real gap in
PAG's repo rather than surface it.

---

<!-- Future entries go below this line. -->
