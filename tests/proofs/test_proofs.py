"""Verify Z3 SMT2 invariant proofs in tests/proofs and tests/output_alias_invariants.smt2."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
TESTS_DIR = PROOFS_DIR.parent

EXPECTED_RESULTS: dict[Path, list[str]] = {
    TESTS_DIR / "output_alias_invariants.smt2": ["unsat", "sat"],
    PROOFS_DIR / "discretization.smt2": ["unsat", "unsat"],
    PROOFS_DIR / "glcm_overflow.smt2": ["unsat", "unsat", "unsat", "unsat"],
    PROOFS_DIR / "sparse_index.smt2": ["unsat", "unsat"],
    PROOFS_DIR / "eigen_scratch.smt2": ["unsat", "unsat", "unsat", "unsat"],
}


@pytest.mark.parametrize(
    ("proof", "expected"),
    list(EXPECTED_RESULTS.items()),
    ids=[p.name for p in EXPECTED_RESULTS],
)
def test_z3_invariant_proof(proof: Path, expected: list[str]) -> None:
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not installed")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    outcomes = [
        line.strip()
        for line in completed.stdout.splitlines()
        if line.strip() in {"sat", "unsat", "unknown"}
    ]
    assert outcomes == expected, f"{proof.name}: stdout={completed.stdout!r}"
