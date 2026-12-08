# Formal Invariants

`mlxradiomics` enforces critical integer-indexing, overflow, discretization, and Metal memory-budget invariants with Z3 SMT2 proofs under [`tests/proofs/`](../tests/proofs) and [`tests/output_alias_invariants.smt2`](../tests/output_alias_invariants.smt2).

## Proof Suite

| Proof | Logic | Verified Invariants | Source Owners |
| --- | --- | --- | --- |
| `discretization.smt2` | `QF_LIA` | 1-based fixed-width integer bins stay in `[1, levels]` within `int32` and preserve ordering; IVH cross-product survival thresholds match exact floor division. | `imaging/preprocessing.py`, `features/ivh.py` |
| `glcm_overflow.smt2` | `QF_BV` | With `N < 2^31`, `c * N - r * col` stays in `(-2^62, 2^62)` without `int64` overflow; NGTDM `Ng * (Ng - 1)` overflows `int32` at `Ng = 46342` but fits `int64` up to `2^31 - 1`; base-`2^24` `ClusterShade` limb products stay below `2^48` and 9-term sums stay below `2^52`. | `features/glcm.py`, `features/distributions.py`, `numerics/eigen.py` |
| `sparse_index.smt2` | `QF_LIA` | 2-variable stride encoding `key = (i - 1) * C + (j - 1)` is non-negative (disjoint from the `-1` invalid sentinel) and injective for `1 <= j <= C`. | `numerics/sparse_counts.py`, `features/sparse_size.py`, `features/sparse_glcm.py` |
| `eigen_scratch.smt2` | `QF_LIA` | Serial (`<= 64`) and parallel (`<= 88`) Jacobi kernels fit in 32 KiB (`8192` floats) of Metal threadgroup memory; Householder vectors move to device workspace above `3962` (`lanes = 256`), bounding threadgroup scratch to `268` floats. | `numerics/eigen.py` |
| `output_alias_invariants.smt2` | `ALL` | Canonical path and live `(device, inode)` file identity indexing is equivalent to pairwise output aliasing checks, whereas canonical path alone fails for existing aliased files. | `workflows/reporting.py` |

## Running Proofs

```bash
.venv/bin/python -m pytest tests/proofs/test_proofs.py
```

Each proof executes `z3 -T:15 -smt2 <file>` in decidable linear/bitvector fragments (`QF_LIA`, `QF_BV`, or small-domain `ALL`) so every check terminates well within the 15 s solver limit.
