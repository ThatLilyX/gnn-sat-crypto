"""
Count XOR constraints that are directly encoded in CNF files.

A k-variable XOR  x1 ^ ... ^ xk = b  is encoded by the 2^(k-1) clauses over exactly those variables whose number of
negated literals has one fixed parity. The detector groups clauses by variable set and reports every group with all
2^(k-1) clauses of one parity (k >= 2; k = 2 is an equivalence x = y or x = -y). It does not find XORs whose encoding
was shortened by subsumption or split across helper variables, so it is a lower bound; --cms adds CryptoMiniSat's
own XOR recovery count (run after its preprocessing, e.g. variable elimination) for comparison.

Usage (from RLAF/):  python tools/count_xors.py "data/paper/test20/*.cnf" [--cms solvers/cryptominisat/cryptominisat5]
"""
import argparse
import glob
import re
import subprocess
from collections import Counter, defaultdict

import numpy as np
from pysat.formula import CNF


def find_xors(clauses: list[list[int]]) -> list[tuple[int, ...]]:
    """ Returns the variable set of every completely encoded XOR (each one covers 2^(k-1) clauses). """
    groups = defaultdict(lambda: (set(), set()))  # variable set -> (clauses with even, odd number of negations)
    for clause in clauses:
        variables = tuple(sorted(abs(lit) for lit in clause))
        if len(variables) < 2 or len(set(variables)) != len(variables):
            continue
        negations = sum(lit < 0 for lit in clause)
        groups[variables][negations % 2].add(tuple(sorted(clause)))
    xors = []
    for variables, by_parity in groups.items():
        k = len(variables)
        for same_parity in by_parity:
            if len(same_parity) == 2 ** (k - 1):
                xors.append(variables)
    return xors


def cms_xors(cms: str, path: str) -> tuple[int, float] | None:
    out = subprocess.run([cms, "--maxconfl", "1", path], capture_output=True, text=True).stdout
    m = re.search(r"\[occ-xor\] found\s+(\d+)\s+avg sz\s+([\d.]+)", out)
    return (int(m.group(1)), float(m.group(2))) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--cms", default=None, help="cryptominisat5 binary, to add its XOR recovery count")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files per pattern")
    args = ap.parse_args()

    print("| instances | clauses | XORs found | sizes (count) | clauses in XORs | variables in XORs | CMS recovers |")
    print("|---|---|---|---|---|---|---|")
    for pattern in args.patterns:
        files = sorted(glob.glob(pattern))[:args.limit]
        n_cls, n_xor, cov, var_cov, sizes, cms_n, cms_sz = [], [], [], [], Counter(), [], []
        for f in files:
            cnf = CNF(from_file=f)
            xors = find_xors(cnf.clauses)
            in_xor = {v for xor in xors for v in xor}
            used = {abs(lit) for clause in cnf.clauses for lit in clause}
            n_cls.append(len(cnf.clauses))
            n_xor.append(len(xors))
            cov.append(sum(2 ** (len(xor) - 1) for xor in xors) / len(cnf.clauses))
            var_cov.append(len(in_xor) / len(used))
            sizes.update(len(xor) for xor in xors)
            if args.cms:
                r = cms_xors(args.cms, f)
                if r:
                    cms_n.append(r[0])
                    cms_sz.append(r[1])
        size_str = ", ".join(f"{k}: {v / len(files):.1f}" for k, v in sorted(sizes.items()))
        cms_str = f"{np.mean(cms_n):.1f} (avg size {np.mean(cms_sz):.1f})" if cms_n else "-"
        print(f"| {pattern} ({len(files)}) | {np.mean(n_cls):,.0f} | {np.mean(n_xor):.1f} "
              f"(min {min(n_xor)}, max {max(n_xor)}) | {size_str} | {np.mean(cov):.1%} | {np.mean(var_cov):.1%} "
              f"| {cms_str} |")


if __name__ == "__main__":
    main()
