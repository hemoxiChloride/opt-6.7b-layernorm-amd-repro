# opt-6.7b-layernorm-amd-repro

Independent reproduction of PAG's claimed **1.33× speedup** for a fused
LayerNorm+Linear kernel on AMD MI300X, using OPT-6.7B attention projection
dimensions (h=4096, batch=32, FP16, single-op micro-benchmark — no inference
engine).

The source under test is PAG's HIP kernel repo:
[Runaraai/opteam-layernorm-amd](https://github.com/Runaraai/opteam-layernorm-amd)
(cloned read-only into `reference/opteam-layernorm-amd` at a pinned commit;
see DECISIONS.md for the hash). This repo contains only reproduction
scaffolding, a minimal FP16 patch, and our measured results — it does not
modify PAG's kernel or fusion math.

The original task specification (cuda-task.txt) asked: given PAG's
`denominator.cpp` HIP kernel that fuses LayerNorm normalization with a
subsequent Linear projection, measure whether the fused path achieves the
claimed 1.33× wall-clock speedup over unfused eager `nn.LayerNorm` +
`nn.Linear` at OPT-6.7B attention-projection scale on MI300X hardware. The
task further required running all four kernel variants (V0–V3), not just V3,
and producing a full JSON artifact for each run — addressing the absence of
raw timing data in PAG's own RESULTS.md.

**Reproduction plan:** see [plan.md](plan.md)  
**Decision log:** see [DECISIONS.md](DECISIONS.md)  
**Results (populated after Phase 3):** see [results/](results/)

---

*Runara Team 2 / Hemakshi Chitte — parallel to gpt-oss-120b-dgx-spark workstream.*
