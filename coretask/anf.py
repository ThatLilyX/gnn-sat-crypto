"""Recover the algebraic (ANF-level) structure of a Grain-of-Salt HiTag2 CNF from the comments the
generator writes into the file. No regeneration and no remapping: every algebraic object the generator
tracks *is* a CNF variable, numbered as in the DIMACS body, so a per-variable prediction on this structure
maps one-to-one back to the variable Glucose branches on, and the existing UNSAT-core labels still apply.

Each `c var <n> <desc>` line names variable n:
  sr[r][t]                      a shift-register (LFSR) state bit, register r at clock t; "(real unknown)"
                                marks the true unknowns (the 48 key/state bits we solve for).
  f[r][t]                       a nonlinear filter-function variable at register r, clock t. HiTag2's
                                nonlinearity is Karnaugh-compiled (--karnaugh) into the clauses of this
                                variable's equation group, so it appears here as one variable, not as
                                explicit product monomials.
  output[k]                     a keystream output bit.
  sr[..]+sr[..]+...             a linear combination (GF(2) XOR) of state bits -- a linearised long XOR.
  cut-xor-var+sr[..]+...        an auxiliary variable introduced to cut a long XOR into pieces.

Every clause in the body is preceded by a `c group <g> <label>` line; a group is one equation of the
system (an output relation, a filter definition, a feedback XOR, or a fixed "help bit"). We keep, per
variable, its kind and indices, and per clause, the group it belongs to, so a graph builder can use
equation nodes in place of anonymous clause nodes. Parsing is pure text (no torch), so it is cheap to test.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


_SR = re.compile(r"^sr\[(\d+)\]\[(\d+)\]$")
_F = re.compile(r"^f\[(\d+)\]\[(\d+)\]$")
_OUT = re.compile(r"^output\[(\d+)\]$")
_SR_TERM = re.compile(r"sr\[(\d+)\]\[(\d+)\]")


@dataclass
class VarInfo:
    var: int                                   # DIMACS variable id, 1-based
    kind: str                                  # sr | filter | output | lincomb | xorcut
    register: int | None = None                # for sr / filter
    time: int | None = None                    # for sr / filter
    index: int | None = None                   # for output[k]
    is_unknown: bool = False                   # sr only: a true unknown (not a fixed help bit)
    factors: list[tuple[int, int]] = field(default_factory=list)  # (register, time) state bits involved


@dataclass
class GroupInfo:
    gid: int
    label: str                                 # e.g. "output[5]", "help bit", or a filter/feedback tag
    clauses: list[int] = field(default_factory=list)  # indices into AnfInstance.clauses


@dataclass
class AnfInstance:
    path: str
    n_vars: int
    n_clauses: int
    vars: dict[int, VarInfo]
    groups: dict[int, GroupInfo]
    clauses: list[tuple[int | None, list[int]]]  # (group id, literals) in file order

    @property
    def real_unknowns(self) -> list[int]:
        return [v for v, info in self.vars.items() if info.is_unknown]


def _parse_var_desc(var: int, desc: str) -> VarInfo:
    desc = desc.strip()
    is_unknown = "(real unknown)" in desc
    if is_unknown:
        desc = desc.replace("(real unknown)", "").strip()

    m = _SR.match(desc)
    if m:
        r, t = int(m.group(1)), int(m.group(2))
        return VarInfo(var, "sr", register=r, time=t, is_unknown=is_unknown, factors=[(r, t)])
    m = _F.match(desc)
    if m:
        return VarInfo(var, "filter", register=int(m.group(1)), time=int(m.group(2)))
    m = _OUT.match(desc)
    if m:
        return VarInfo(var, "output", index=int(m.group(1)))

    factors = [(int(r), int(t)) for r, t in _SR_TERM.findall(desc)]
    kind = "xorcut" if desc.startswith("cut-xor-var") else "lincomb"
    return VarInfo(var, kind, factors=factors)


def parse_anf(path: str) -> AnfInstance:
    """Parse one Grain-of-Salt CNF into its algebraic structure. Raises ValueError if the file has no
    `p cnf` header or if the variable dictionary does not cover 1..n_vars."""
    n_vars = n_clauses = None
    vars_: dict[int, VarInfo] = {}
    groups: dict[int, GroupInfo] = {}
    clauses: list[tuple[int | None, list[int]]] = []
    cur_group: int | None = None

    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("p "):
                parts = line.split()
                n_vars, n_clauses = int(parts[2]), int(parts[3])
            elif line.startswith("c group "):
                rest = line[len("c group "):]
                num, _, label = rest.partition(" ")
                cur_group = int(num)
                if cur_group not in groups:
                    groups[cur_group] = GroupInfo(cur_group, label.strip())
            elif line.startswith("c var "):
                rest = line[len("c var "):]
                num, _, desc = rest.partition(" ")
                v = int(num)
                vars_[v] = _parse_var_desc(v, desc)
            elif line.startswith("c"):
                continue  # section header or banner
            else:
                lits = [int(tok) for tok in line.split()]
                if lits and lits[-1] == 0:
                    lits = lits[:-1]
                idx = len(clauses)
                clauses.append((cur_group, lits))
                if cur_group is not None:
                    groups[cur_group].clauses.append(idx)

    if n_vars is None:
        raise ValueError(f"{path}: no 'p cnf' header")
    missing = [v for v in range(1, n_vars + 1) if v not in vars_]
    if missing:
        raise ValueError(f"{path}: variable dictionary missing {len(missing)} of {n_vars} vars "
                         f"(first few: {missing[:5]})")
    return AnfInstance(path, n_vars, n_clauses, vars_, groups, clauses)
