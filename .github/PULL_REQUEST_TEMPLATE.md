## What Changed
Concise summary of the change and the specific bottleneck or bug it addresses.

## Evidence & Reproducibility
> **No unverified claims.** Every performance, memory, or quality claim must link to a real command and verbatim output or JSON artifact in `benchmarks/results/`.

- **Command(s) run:**
```powershell
# e.g., pytest -q
# e.g., python scripts/verify_all.py
```
- **Observed output / artifact:**
  - Tests: `pytest -q` -> (paste exact pass count)
  - Verification: `python scripts/verify_all.py` -> (paste exact result)
  - Benchmark artifact (if applicable): `benchmarks/results/<file>.json`

## Falsification & Regression Check
- [ ] No fabricated, extrapolated, or synthetic numbers presented as live hardware results
- [ ] Synthetic/mock modes are explicitly labeled in both code and output JSON
- [ ] Numerical parity verified against reference (`max_abs` / `max_rel` reported if touching kernels/codecs)
- [ ] Windows Shared GPU Memory / VRAM headroom guardrails preserved (if touching `server/` or `scripts/launch.py`)
- [ ] Documentation updated (`README.md` / `ARCHITECTURE.md` / `BASELINE_FACTS.json` if headline metrics changed)
