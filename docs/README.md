# Documentation

Start with these:

| Document | Read it for |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | the parts of the system and how a request passes through them |
| [INVENTION_REPORT.md](INVENTION_REPORT.md) | each piece that was built, its source, and its measured result |
| [LESSONS_FROM_THE_ROOFLINE.md](LESSONS_FROM_THE_ROOFLINE.md) | what failed, with numbers and causes |
| [ROOFLINE_100TPS_PLAN.md](ROOFLINE_100TPS_PLAN.md) | what limits decode speed on this hardware, and the open options |
| [HARNESS_GAP_AUDIT.md](HARNESS_GAP_AUDIT.md) | what the coding agent can do, and what it lacks |
| [BENCHMARK_PLAYBOOK.md](BENCHMARK_PLAYBOOK.md) | how to repeat the kernel measurements |

Background studies:

- Other engines: [ARCH_STUDY_STRATA_MAGNITUDE_VLLM.md](ARCH_STUDY_STRATA_MAGNITUDE_VLLM.md),
  [REA_SYNTHESIS.md](REA_SYNTHESIS.md), [RESEARCH_SWEEP.md](RESEARCH_SWEEP.md)
- Sparse attention index: [KVQSA_REA.md](KVQSA_REA.md), [QSA_SLAB_REDESIGN.md](QSA_SLAB_REDESIGN.md)
- Pruning: [DCEP_DOMAIN_PRUNING_REPORT.md](DCEP_DOMAIN_PRUNING_REPORT.md)
- Prompt and settings search: [META_HARNESS_STUDY.md](META_HARNESS_STUDY.md)

The other files are dated working notes. They record what was known on that day, and later measurements replace some of
their numbers. Where a note and the main [README](../README.md) disagree, the README and its result files are current.
