"""Shared machinery for the fidelity-ablation experiments (A, B, N1, N2, N3).

See ../../Real-Hardware Experiments/ for the designs. Entry point: run.py.

Every PUB is a full-chip ISA circuit built by placing small programs on physical regions
(Heron cells, Nighthawk 2x2 cells or blocks). Each placed program gets its own classical
register, so each region's outcome is read on its own. PUB metadata says which register is
a victim, which program the PUB runs, and which condition it represents.
"""
import json
import math
import os
import sys
import time
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # quOS_osdi26 (or nighthawk_exp/ in the standalone bundle)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# where programs and topology files are looked up: the repository layout first, then the bundle's
QASM_DIRS = [os.path.join(ROOT, "..", "QASMBench", s) for s in ("small", "medium")] + [os.path.join(ROOT, "programs")]
TOPOLOGY_DIRS = [os.path.join(ROOT, "results", "topology"), os.path.join(ROOT, "topology")]

BASIS = ["cz", "id", "rz", "sx", "x"]
DEAD = 0.5          # error at or above this marks a dead qubit / disabled coupler
ALIGN = 16          # delays are rounded to multiples of this many dt
NH_COLS, NH_ROWS = 10, 12
NH_DT = 4e-9
NH_DURATIONS_DT = {"sx": 10, "x": 10, "id": 10, "cz": 17, "measure": 335, "reset": 100}   # phoenix, Dec 3-4

MACHINE = {"ibm_fez": "heron", "ibm_kingston": "heron", "ibm_marrakesh": "heron",
           "ibm_chicago": "nighthawk", "ibm_phoenix": "nighthawk"}   # both Nighthawk r2, same 12x10 lattice
DEFAULT_REP_DELAY = {"heron": 250e-6, "nighthawk": 1e-6}

# Cost model, calibrated on the dispatch-overhead runs (results/dispatch_overhead_*):
#   span  = job_overhead + sum over PUBs of shots * t_shot
#   t_shot = rep_delay + base + circuit duration, with base fitted so adder_n4 reproduces
#            the measured per-shot time at the reference rep_delay
#   billed = ceil(span + bill_pad)
# Checks against the measured jobs (zero-usage rows excluded):
#   fez: ceil(span + 0.6) gives 67 s for the batch run (67 s billed) and matches 45 of 54 jobs exactly;
#        t_shot predicts 262 / 352 us for bigadder_n18 / adder_n118 against 277 / 363 measured, hence shot_scale.
#   chicago: billing is noisier (span 2.4 s -> 3 s, 2.5 s -> 5 s); bill_pad 1.5 is the middle of the data.
#   phoenix: no measurements of its own yet; the Nighthawk (chicago) numbers are used for it.
COST = {"heron": {"job_overhead": 1.04, "ref_shot": 240e-6, "ref_rep_delay": 250e-6,        # fez batch, Nov 28
                  "shot_scale": 1.05, "bill_pad": 0.6},
        "nighthawk": {"job_overhead": 1.35, "ref_shot": 27.9e-6, "ref_rep_delay": 1e-6,     # chicago, Nov 23-27
                      "shot_scale": 1.0, "bill_pad": 1.5}}
MIN_SHOT_EXTRA = 5e-6


# ================================================================ backends

def machine_of(backend_name):
    if backend_name not in MACHINE:
        raise SystemExit(f"unknown backend {backend_name!r}; known: {sorted(MACHINE)}")
    return MACHINE[backend_name]


def topology_file(backend_name):
    for d in TOPOLOGY_DIRS:
        p = os.path.join(d, backend_name + ".json")
        if os.path.exists(p):
            return p
    raise SystemExit(f"no topology file for {backend_name} in {TOPOLOGY_DIRS}")


def sim_backend(machine, name="ibm_chicago"):
    """Offline stand-in: FakeFez for Heron; a GenericBackendV2 on the named Nighthawk's real coupling map."""
    if machine == "heron":
        from qiskit_ibm_runtime.fake_provider import FakeFez
        return FakeFez()
    from qiskit.providers.fake_provider import GenericBackendV2
    d = json.load(open(topology_file(name)))
    b = GenericBackendV2(num_qubits=d["num_qubits"], coupling_map=[list(e) for e in d["edges"]],
                         basis_gates=BASIS, seed=7)
    # The generic model's durations are not Nighthawk's (its square_root_n18 shot was ~5x too long, and its
    # reset longer than its readout). Use phoenix's, read from IBM's returned schedules (Dec 3-4): dt 4 ns,
    # sx / x 10 dt, cz 17 dt (17-24 on a few couplers), readout 335 dt for every qubit (the N2 / N3 layout
    # relies on one length), reset 100 dt. Error rates stay generic.
    from qiskit.transpiler import InstructionProperties
    b.target.dt = NH_DT
    for name, n_dt in NH_DURATIONS_DT.items():
        if name not in b.target.operation_names:
            continue
        for qargs, p in list(b.target[name].items()):
            b.target.update_instruction_properties(
                name, qargs, InstructionProperties(duration=n_dt * NH_DT, error=p.error if p else None))
    return b


def real_backend(name, env):
    """env: a file with API_KEY and CRN (optional CHANNEL, default ibm_cloud), looked up as given and then
    relative to ROOT. Without API_KEY in it, the account saved with QiskitRuntimeService.save_account is used."""
    from dotenv import dotenv_values
    from qiskit_ibm_runtime import QiskitRuntimeService
    path = env if os.path.exists(env) else os.path.join(ROOT, env)
    cfg = dotenv_values(path) if os.path.exists(path) else {}
    if cfg.get("API_KEY"):
        svc = QiskitRuntimeService(channel=cfg.get("CHANNEL") or "ibm_cloud", token=cfg["API_KEY"],
                                   instance=cfg.get("CRN") or None)
    else:
        svc = QiskitRuntimeService()
    return svc, svc.backend(name)


def rep_delays(backend, machine):
    """(default, minimum) rep_delay in seconds."""
    try:
        conf = backend.configuration()
        return float(conf.default_rep_delay), float(conf.rep_delay_range[0])
    except Exception:  # noqa: BLE001 - fake/generic backends
        return DEFAULT_REP_DELAY[machine], 0.0


# ================================================================ calibration and defects

def err(target, op, qubits):
    if op not in target.operation_names:
        return None
    p = target[op].get(tuple(qubits))
    return None if p is None else p.error


def cz_err(target, a, b):
    for e in ((a, b), (b, a)):
        if "cz" in target.operation_names and e in target["cz"]:
            p = target["cz"][e]
            return p.error if p is not None and p.error is not None else 0.0
    return None


def defects(target, topology_json=None):
    """Dead qubits and disabled couplers from the target, optionally merged with a fetched topology file."""
    dead, off = set(), set()
    for q in range(target.num_qubits):
        for op in ("sx", "measure"):
            e = err(target, op, (q,))
            if e is not None and e >= DEAD:
                dead.add(q)
    if "cz" in target.operation_names:
        for (a, b), p in target["cz"].items():
            if p is not None and p.error is not None and p.error >= DEAD:
                off.add((min(a, b), max(a, b)))
    if topology_json:
        d = json.load(open(topology_json))
        for key in ("1q", "readout"):
            for q, v in d["cal"][key].items():
                if v is None or v >= DEAD:
                    dead.add(int(q))
        for k, v in d["cal"]["2q"].items():
            if v["error"] >= DEAD:
                a, b = map(int, k.split(":")[1].split("-"))
                off.add((min(a, b), max(a, b)))
    return dead, off


def coupling_graph(target):
    adj = {q: set() for q in range(target.num_qubits)}
    if "cz" in target.operation_names:
        for (a, b) in target["cz"]:
            adj[a].add(b)
            adj[b].add(a)
    return adj


def distance(adj, A, B):
    """Shortest number of links between qubit sets A and B."""
    B = set(B)
    seen = {q: 0 for q in A}
    dq = deque(A)
    while dq:
        q = dq.popleft()
        if q in B:
            return seen[q]
        for n in adj[q]:
            if n not in seen:
                seen[n] = seen[q] + 1
                dq.append(n)
    return math.inf


# ================================================================ regions

def make_region(name, phys, local_edges, target, dead, off):
    """A physical region: phys[k] hosts local qubit k; local_edges are couplers between local qubits."""
    pedges = [(phys[a], phys[b]) for a, b in local_edges]
    errs = [cz_err(target, a, b) for a, b in pedges]
    usable = (not (set(phys) & dead) and all(e is not None for e in errs)
              and not any((min(a, b), max(a, b)) in off for a, b in pedges))
    score = sum(e for e in errs if e is not None) + sum(err(target, "measure", (q,)) or 0 for q in phys)
    return {"name": name, "phys": list(phys), "local_edges": [list(e) for e in local_edges],
            "usable": bool(usable), "score": float(score)}


def heron_cells(target, dead, off):
    from vm_constants_heronr2_Cshape import vms
    cells = {}
    for i, row in enumerate(vms):
        for j, path in enumerate(row):
            cells[(i, j)] = make_region(f"cell({i},{j})", path, [(k, k + 1) for k in range(len(path) - 1)],
                                        target, dead, off)
    return cells


def nh_rect(r0, c0, h, w, target, dead, off, name=None):
    """h x w rectangle of the Nighthawk lattice with its top-left qubit at (r0, c0); local index r*w + c."""
    if r0 < 0 or c0 < 0 or r0 + h > NH_ROWS or c0 + w > NH_COLS:
        return None
    phys = [NH_COLS * (r0 + r) + c0 + c for r in range(h) for c in range(w)]
    edges = [(r * w + c, r * w + c + 1) for r in range(h) for c in range(w - 1)]
    edges += [(r * w + c, (r + 1) * w + c) for r in range(h - 1) for c in range(w)]
    return make_region(name or f"rect({r0},{c0},{h}x{w})", phys, edges, target, dead, off)


def nh_cells(target, dead, off):
    """2x2 cells of the no-padding Nighthawk grid (6 x 5 cells)."""
    return {(i, j): nh_rect(2 * i, 2 * j, 2, 2, target, dead, off, name=f"cell({i},{j})")
            for i in range(NH_ROWS // 2) for j in range(NH_COLS // 2)}


def pick_spread(regions, k, adjacent):
    """Best, worst and (if k == 3) median usable regions by score, pairwise not adjacent."""
    keys = sorted((key for key, r in regions.items() if r["usable"]), key=lambda key: regions[key]["score"])
    if not keys:
        raise SystemExit("no usable region")
    chosen = [keys[0]]
    for cand in reversed(keys):
        if all(not adjacent(cand, c) and cand != c for c in chosen):
            chosen.append(cand)
            break
    if k == 3:
        mid = len(keys) // 2
        for cand in sorted(keys, key=lambda key: abs(keys.index(key) - mid)):
            if all(not adjacent(cand, c) and cand != c for c in chosen):
                chosen.insert(1, cand)
                break
    if len(chosen) < k:
        raise SystemExit(f"could not find {k} non-adjacent usable regions")
    return chosen


def grid_adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1


# ================================================================ programs (logical circuits)

def flatten(circ, name="v"):
    """Same circuit with one classical register `name` holding every clbit in order."""
    from qiskit import ClassicalRegister, QuantumCircuit
    out = QuantumCircuit(circ.num_qubits)
    cr = ClassicalRegister(circ.num_clbits, name)
    out.add_register(cr)
    for inst in circ.data:
        qs = [circ.find_bit(q).index for q in inst.qubits]
        cs = [cr[circ.find_bit(c).index] for c in inst.clbits]
        out.append(inst.operation, qs, cs)
    out.name = circ.name
    return out


def qasmbench(name):
    from qiskit import QuantumCircuit
    for d in QASM_DIRS:
        for p in (os.path.join(d, name, name + ".qasm"), os.path.join(d, name + ".qasm")):
            if not os.path.exists(p):
                continue
            c = flatten(QuantumCircuit.from_qasm_file(p))
            c.name = name
            return c
    raise SystemExit(f"QASMBench circuit {name!r} not found")


def ghz(n):
    from qiskit import QuantumCircuit
    c = QuantumCircuit(n, n, name=f"ghz{n}")
    c.h(0)
    for k in range(n - 1):
        c.cx(k, k + 1)
    c.measure(range(n), range(n))
    return flatten(c)


def is_native(name):
    return name in ("probe", "meas", "xall", "ramsey")


def ideal_dist(circ):
    """Exact output distribution of a circuit whose measurements are all at the end."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    body = QuantumCircuit(circ.num_qubits)
    meas = {}
    for inst in circ.data:
        name = inst.operation.name
        qs = [circ.find_bit(q).index for q in inst.qubits]
        if name == "measure":
            meas[circ.find_bit(inst.clbits[0]).index] = qs[0]
        elif name in ("barrier", "delay"):
            continue
        else:
            if any(q in meas.values() for q in qs):
                raise ValueError(f"{circ.name}: gate after measurement; ideal_dist needs final measurements")
            body.append(inst.operation, qs)
    nc = circ.num_clbits
    order = sorted(meas)
    probs = Statevector(body).probabilities_dict(qargs=[meas[c] for c in order])
    out = {}
    for key, p in probs.items():
        if p < 1e-12:
            continue
        bits = ["0"] * nc
        for pos, c in enumerate(order):
            bits[nc - 1 - c] = key[len(key) - 1 - pos]
        k = "".join(bits)
        out[k] = out.get(k, 0.0) + float(p)
    return out


# ================================================================ placement

class Placer:
    """Builds full-chip ISA PUB circuits from programs compiled once per region shape."""

    def __init__(self, backend, seed=11, opt_level=3):
        self.backend, self.target = backend, backend.target
        self.dt = backend.dt
        self.seed, self.opt = seed, opt_level
        self._cache = {}

    # ---- local programs (on len(region.phys) local qubits, one register 'v')
    def local(self, prog, region, **kw):
        """prog: 'probe' | 'meas' | 'xall' | 'ramsey' | 'ghzN' | QASMBench name.
        (Aggressor bodies of the spatial experiments are built in spatial.py.)"""
        n = len(region["phys"])
        key = (prog, n, tuple(map(tuple, region["local_edges"])), tuple(sorted(kw.items())))
        if key in self._cache:
            return self._cache[key]
        from qiskit import ClassicalRegister, QuantumCircuit, transpile
        from qiskit.transpiler import CouplingMap
        if is_native(prog):
            c = QuantumCircuit(n)
            c.add_register(ClassicalRegister(n, "v"))
            if prog == "xall":
                c.x(range(n))
            elif prog == "ramsey":
                c.sx(range(n))
                c.delay(self.dt_units(kw.get("t", 10e-6)), range(n), unit="dt")
                c.sx(range(n))
            c.measure(range(n), range(n))
            c.name = prog
        else:
            logical = ghz(int(prog[3:])) if prog.startswith("ghz") else qasmbench(prog)
            if logical.num_qubits > n:
                raise SystemExit(f"{prog} needs {logical.num_qubits} qubits; region has {n}")
            cm = CouplingMap([tuple(e) for e in region["local_edges"]])
            cm.make_symmetric()
            c = transpile(logical, basis_gates=BASIS, coupling_map=cm, optimization_level=self.opt,
                          seed_transpiler=self.seed)
            c.name = prog
        self._cache[key] = c
        return c

    @staticmethod
    def _stress(c, edges, layers):
        """Alternating CZ matchings with an X layer between them."""
        m1, m2, used = [], [], set()
        for a, b in edges:
            if a not in used and b not in used:
                m1.append((a, b))
                used |= {a, b}
        m2 = [tuple(e) for e in edges if tuple(e) not in m1]
        for k in range(layers):
            for a, b in (m1 if k % 2 == 0 else m2):
                c.cz(a, b)
            c.x(range(c.num_qubits))

    def dt_units(self, seconds):
        return max(ALIGN, int(round(seconds / self.dt / ALIGN)) * ALIGN)

    # ---- full-chip PUB
    def pub(self, placements, name=""):
        """placements: list of (local circuit, region, register name or None)."""
        from qiskit import ClassicalRegister, QuantumCircuit
        qc = QuantumCircuit(self.target.num_qubits, name=name)
        used = set()
        for local, region, reg in placements:
            phys = region["phys"][:local.num_qubits]
            if set(phys) & used:
                raise ValueError(f"{name}: regions overlap at {sorted(set(phys) & used)}")
            used |= set(phys)
            if local.num_clbits:
                cr = ClassicalRegister(local.num_clbits, reg)
                qc.add_register(cr)
                qc.compose(local, qubits=phys, clbits=list(cr), inplace=True)
            else:
                qc.compose(local, qubits=phys, inplace=True)
        return self.finalize(qc)

    def finalize(self, qc):
        """Fix CZ direction where the target only lists one, then check every instruction is supported."""
        from qiskit import QuantumCircuit
        out = QuantumCircuit(*qc.qregs, *qc.cregs, name=qc.name)
        for inst in qc.data:
            name = inst.operation.name
            qs = tuple(qc.find_bit(q).index for q in inst.qubits)
            if name == "cz" and not self.target.instruction_supported("cz", qs):
                qs = qs[::-1]
            if name != "barrier" and not self.target.instruction_supported(name, qs):
                raise ValueError(f"{qc.name}: {name} on {qs} is not supported by {self.backend.name}")
            out.append(inst.operation, [out.qubits[q] for q in qs], inst.clbits)
        return out

    def op_duration(self, op, qs):
        """Duration in seconds of one instruction on physical qubits qs, from the target."""
        name = op.name
        if name == "barrier":
            return 0.0
        if name == "delay":
            return op.duration * (self.dt if op.unit == "dt" else 1.0)
        p = self.target[name].get(tuple(qs)) if name in self.target.operation_names else None
        d = p.duration if (p is not None and p.duration) else 0.0
        if name == "reset" and not d:   # offline models without a reset duration
            mp = self.target["measure"].get((qs[0],))
            d = (mp.duration if mp is not None and mp.duration else 1.5e-6) + 1e-6
        return d

    def timeline(self, qc, policy="asap"):
        """[(name, qubits, start, duration)] in seconds, scheduling as soon (asap) or as late (alap) as
        possible. A barrier makes every qubit it spans wait for the others."""
        ops = [(inst.operation, [qc.find_bit(q).index for q in inst.qubits]) for inst in qc.data]
        if policy == "alap":
            ops = ops[::-1]
        t, rows = {}, []
        for op, qs in ops:
            start = max((t.get(q, 0.0) for q in qs), default=0.0)
            d = self.op_duration(op, qs)
            for q in qs:
                t[q] = start + d
            rows.append((op.name, qs, start, d))
        if policy == "alap":
            total = max(t.values(), default=0.0)
            rows = [(n, qs, total - st - d, d) for n, qs, st, d in rows[::-1]]
        return rows

    def duration(self, qc):
        """Duration in seconds from target durations (the same under either policy)."""
        return max((st + d for _, _, st, d in self.timeline(qc)), default=0.0)

    def to_dt(self, seconds):
        """Seconds as a whole number of dt (both machines accept any whole number: granularity 1)."""
        return int(round(seconds / self.dt))


# ================================================================ jobs and storage

def job(name, pubs, rep_delay, init_qubits=True, **meta):
    """pubs: list of (circuit, meta dict)."""
    return {"name": name, "rep_delay": rep_delay, "init_qubits": init_qubits, "pubs": pubs, "meta": meta}


def predecessor(j, n, order):
    """Index of the PUB that runs just before PUB j in each shot (cyclic). `order` is the list of PUB
    indices in execution order (see exec_order), or 'listed' / 'reversed'."""
    if isinstance(order, (list, tuple)):
        return order[order.index(j) - 1]
    return (j + 1) % n if order == "reversed" else (j - 1) % n


def exec_order(result):
    """Order in which the PUBs of a job ran inside each shot, from the result's execution span, or None.

    IBM does not run the PUBs in a fixed order: on fez, 2 PUBs ran reversed, 6 ran listed with two
    swapped, 8 ran listed (2026-11-30 / 12-01). The span's data-slice map lists the PUBs in the order
    they ran; it matched the order measured from qubit states (pub_order.py) in all three jobs. The
    map is a private attribute of DoubleSliceSpan and its order is undocumented."""
    try:
        spans = list(result.metadata["execution"]["execution_spans"])
        if len(spans) != 1:
            return None
        order = [int(k) for k in spans[0]._data_slices]
        return order if sorted(order) == list(range(len(result))) else None
    except Exception:  # noqa: BLE001
        return None


def cost_model(placer, machine, shots_default):
    c = COST[machine]
    ref = placer.pub([(placer.local("adder_n4", {"phys": list(range(4)),
                                                  "local_edges": [[0, 1], [1, 2], [2, 3]]}),
                       {"phys": _ref_phys(placer.target), "local_edges": []}, "v")])
    base = c["ref_shot"] - c["ref_rep_delay"] - placer.duration(ref)

    def estimate(j, shots=None):
        shots = shots or shots_default
        span = c["job_overhead"]
        for circ, _ in j["pubs"]:
            dur = placer.duration(circ)
            span += shots * c["shot_scale"] * max(j["rep_delay"] + base + dur, dur + MIN_SHOT_EXTRA)
        return span, math.ceil(span + c["bill_pad"])
    return estimate


def _ref_phys(target):
    """Four connected qubits for the reference circuit (a path)."""
    adj = coupling_graph(target)
    for q in range(target.num_qubits):
        path = [q]
        while len(path) < 4:
            nxt = [n for n in adj[path[-1]] if n not in path]
            if not nxt:
                break
            path.append(min(nxt))
        if len(path) == 4:
            return path
    raise RuntimeError("no 4-qubit path")


def save_manifest(out_dir, manifest, jobs=None):
    os.makedirs(out_dir, exist_ok=True)
    m = dict(manifest)
    if jobs is not None:
        m["jobs"] = [{k: v for k, v in j.items() if k != "pubs"} | {"pubs": [meta for _, meta in j["pubs"]]}
                     for j in jobs]
        from qiskit import qpy
        with open(os.path.join(out_dir, "circuits.qpy"), "wb") as f:
            qpy.dump([c for j in jobs for c, _ in j["pubs"]], f)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1, default=str)
    return m


def load(out_dir):
    m = json.load(open(os.path.join(out_dir, "manifest.json")))
    rpath = os.path.join(out_dir, "results.json")
    r = json.load(open(rpath)) if os.path.exists(rpath) else {}
    return m, r


# ================================================================ local simulation

def _components(qc):
    """Groups of qubits that must be simulated together: linked by a multi-qubit gate, or measured
    into the same classical register (so each register's outcome comes from one simulation)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    reg_anchor = {}
    for inst in qc.data:
        if inst.operation.name == "barrier":   # timing only; must not link regions
            continue
        qs = [qc.find_bit(q).index for q in inst.qubits]
        for q in qs:
            find(q)
        for q in qs[1:]:
            parent[find(q)] = find(qs[0])
        if inst.operation.name == "measure":
            reg = qc.find_bit(inst.clbits[0]).registers[0][0].name
            if reg in reg_anchor:
                parent[find(qs[0])] = find(reg_anchor[reg])
            else:
                reg_anchor[reg] = qs[0]
    comps = {}
    for q in list(parent):
        comps.setdefault(find(q), []).append(q)
    return [sorted(v) for v in comps.values()]


def _noise(target, phys):
    """Depolarizing gate errors and symmetric readout errors from the target, on compact indices."""
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    nm = NoiseModel(basis_gates=BASIS)
    idx = {q: i for i, q in enumerate(phys)}
    for q, i in idx.items():
        for g in ("sx", "x"):
            e = err(target, g, (q,))
            if e:
                nm.add_quantum_error(depolarizing_error(min(e * 1.5, 0.7), 1), g, [i])
        m = err(target, "measure", (q,))
        if m:
            m = min(m, 0.5)
            nm.add_readout_error(ReadoutError([[1 - m, m], [m, 1 - m]]), [i])
    for a in phys:
        for b in phys:
            if a < b:
                e = cz_err(target, a, b)
                if e:
                    dep = depolarizing_error(min(e * 1.25, 0.9), 2)
                    nm.add_quantum_error(dep, "cz", [idx[a], idx[b]])
                    nm.add_quantum_error(dep, "cz", [idx[b], idx[a]])
    return nm


def simulate_pub(qc, target, shots, seed):
    """Counts per classical register, simulating each group of interacting qubits on its own."""
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    out = {}
    reg_of = {}
    for cr in qc.cregs:
        for b in cr:
            reg_of[b] = cr
    for comp in _components(qc):
        cset = set(comp)
        regs = []
        for inst in qc.data:
            if inst.operation.name == "measure" and qc.find_bit(inst.qubits[0]).index in cset:
                cr = reg_of[inst.clbits[0]]
                if cr not in regs:
                    regs.append(cr)
        if not regs:
            continue
        idx = {q: i for i, q in enumerate(comp)}
        small = QuantumCircuit(len(comp))
        newregs = {}
        for cr in regs:
            ncr = ClassicalRegister(cr.size, cr.name)
            small.add_register(ncr)
            newregs[cr] = ncr
        for inst in qc.data:
            qs = [qc.find_bit(q).index for q in inst.qubits]
            if not qs or qs[0] not in cset or inst.operation.name == "barrier":
                continue
            cl = [newregs[reg_of[c]][reg_of[c].index(c)] for c in inst.clbits]
            small.append(inst.operation, [idx[q] for q in qs], cl)
        sampler = AerSampler(options={"backend_options": {"noise_model": _noise(target, comp)},
                                      "run_options": {"seed": seed}})
        res = sampler.run([small], shots=shots).result()[0]
        for cr in regs:
            out[cr.name] = getattr(res.data, cr.name).get_counts()
    return out


def flip(counts, p, rng):
    """Synthetic disturbance: flip every bit independently with probability p."""
    keys = list(counts)
    n = len(keys[0])
    samples = np.repeat(np.array([[c == "1" for c in k] for k in keys], dtype=bool),
                        [counts[k] for k in keys], axis=0)
    samples ^= rng.random(samples.shape) < p
    out = {}
    for row in samples:
        k = "".join("1" if b else "0" for b in row)
        out[k] = out.get(k, 0) + 1
    assert len(k) == n
    return out


def run_sim(jobs, target, shots, seed, inject, order, out_dir, manifest):
    """Simulate every PUB. `inject` > 0 adds a synthetic disturbance to the worst-case conditions:
    PUBs that follow an 'xall' PUB (interleaving experiments) or carry meta['inject'] (spatial ones).
    `order`: 'listed', 'reversed', or 'shuffle' (listed with random neighbour swaps, different per job,
    as seen on fez). The order used is saved with each job's results, as fetch does for real jobs."""
    rng = np.random.default_rng(seed)
    results = {}
    t0 = time.time()
    kind = order
    for jn, j in enumerate(jobs):
        n = len(j["pubs"])
        order = list(range(n))[::-1] if kind == "reversed" else list(range(n))
        if kind == "shuffle":
            for i in range(n - 1):
                if rng.random() < 0.3:
                    order[i], order[i + 1] = order[i + 1], order[i]
        per = []
        for k, (circ, meta) in enumerate(j["pubs"]):
            counts = simulate_pub(circ, target, shots, seed + 1000 * jn + k)
            prev = j["pubs"][predecessor(k, n, order)][1].get("program")
            hit = meta.get("inject") or (meta.get("victim_pub") and prev == "xall" and meta.get("program") != "xall")
            if inject > 0 and hit:
                for reg in meta.get("victim_regs", []):
                    counts[reg] = flip(counts[reg], inject, rng)
            per.append(counts)
        results[j["name"]] = {"pubs": per, "exec_order": order}
        print(f"  simulated {j['name']} ({n} PUBs, {time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f)
    return results


# ================================================================ IBM

def submit(jobs, backend, shots, out_dir, manifest):
    import ibm_schedule_timing
    from qiskit_ibm_runtime import Batch, SamplerV2 as Sampler
    with Batch(backend=backend) as batch:
        sampler = Sampler(mode=batch)
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.twirling.enable_gates = False
        sampler.options.twirling.enable_measure = False
        ibm_schedule_timing.enable(sampler)
        for j in jobs:
            sampler.options.execution.rep_delay = j["rep_delay"]
            sampler.options.execution.init_qubits = j["init_qubits"]
            jb = sampler.run([c for c, _ in j["pubs"]], shots=shots)
            j["job_id"] = jb.job_id()
            print(f"submitted {j['name']}: {jb.job_id()}", flush=True)
            save_manifest(out_dir, manifest, jobs)  # ids on disk before waiting
        manifest["batch_id"] = batch.session_id
    save_manifest(out_dir, manifest, jobs)


def fetch(service, out_dir):
    """Download every submitted job not yet in results.json. Waits for running jobs; a job that failed
    or was cancelled is recorded in errors.json and skipped (a later fetch tries it again)."""
    import ibm_schedule_timing
    m, results = load(out_dir)
    epath = os.path.join(out_dir, "errors.json")
    errors = {}
    for j in m["jobs"]:
        if j["name"] in results or not j.get("job_id"):
            continue
        jb = None
        try:
            jb = service.job(j["job_id"])
            res = jb.result()
        except Exception as e:  # noqa: BLE001 - failed / cancelled / unknown job
            try:
                status = str(jb.status()) if jb is not None else "not found"
            except Exception:  # noqa: BLE001
                status = "unknown"
            errors[j["name"]] = {"job_id": j["job_id"], "status": status, "error": repr(e)}
            print(f"FAILED {j['name']} ({j['job_id']}): {status}: {e}", flush=True)
            continue
        per = []
        for pub, meta in zip(res, j["pubs"]):
            per.append({reg: getattr(pub.data, reg).get_counts() for reg in meta["regs"]})
        entry = {"pubs": per, "exec_order": exec_order(res)}
        try:
            entry["usage"] = jb.metrics().get("usage")
            entry["span_s"] = float(res.metadata["execution"]["execution_spans"].duration)
        except Exception:  # noqa: BLE001
            pass
        entry["schedule"] = ibm_schedule_timing.save(res, os.path.join(out_dir, "schedules"), prefix=j["name"])
        results[j["name"]] = entry
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(results, f)
        print(f"fetched {j['name']} usage={entry.get('usage')}", flush=True)
    if errors:
        with open(epath, "w") as f:
            json.dump(errors, f, indent=1)
    elif os.path.exists(epath):
        os.remove(epath)
    return m, results


# ================================================================ statistics

R_BOOT = 4000


def _vectors(counts, ideal):
    keys = sorted(set(counts) | set(ideal))
    n = np.array([counts.get(k, 0) for k in keys], dtype=float)
    q = np.array([ideal.get(k, 0.0) for k in keys])
    return n, q / q.sum()


def hellinger(counts, ideal):
    n, q = _vectors(counts, ideal)
    p = n / n.sum()
    return float(np.sqrt(max(0.0, 1.0 - np.sqrt(p) @ np.sqrt(q))))


def tvd(counts, ideal):
    n, q = _vectors(counts, ideal)
    return float(0.5 * np.abs(n / n.sum() - q).sum())


def boot_hellinger(counts, ideal, rng, R=R_BOOT):
    n, q = _vectors(counts, ideal)
    N = int(n.sum())
    P = rng.multinomial(N, n / N, size=R) / N
    return np.sqrt(np.clip(1.0 - np.sqrt(P) @ np.sqrt(q), 0.0, 1.0))


def merge(*counts):
    out = {}
    for c in counts:
        for k, v in c.items():
            out[k] = out.get(k, 0) + v
    return out


def _mean_d(counts_list, ideal, rng=None):
    """Mean Hellinger distance over equal-sized copies (point, or bootstrap array if rng is given).
    Distances are averaged rather than counts pooled: the finite-shot bias of d depends on the
    shot count, so comparing a 4,000-shot condition with an 8,000-shot pooled baseline is biased."""
    if rng is None:
        return float(np.mean([hellinger(c, ideal) for c in counts_list]))
    return np.mean([boot_hellinger(c, ideal, rng) for c in counts_list], axis=0)


def delta_stats(pairs, ideal, rng):
    """pairs: [(condition counts list, baseline counts list)], one per job. Each list holds the
    copies of that condition in the job. Returns Δ = d(cond) - d(base), pooled over jobs."""
    if not pairs:
        return None
    pts, boots = [], []
    for c, b in pairs:
        c = c if isinstance(c, list) else [c]
        b = b if isinstance(b, list) else [b]
        pts.append(_mean_d(c, ideal) - _mean_d(b, ideal))
        boots.append(_mean_d(c, ideal, rng) - _mean_d(b, ideal, rng))
    B = np.mean(boots, axis=0)
    lo, hi = np.percentile(B, [2.5, 97.5])
    # one-sided bootstrap p-value for "the condition is worse than the baseline" (Δ > 0)
    p = (np.sum(B <= 0) + 1) / (len(B) + 1)
    return {"delta": float(np.mean(pts)), "ci": [float(lo), float(hi)], "p_worse": float(p), "n_jobs": len(pairs)}


def floor_of(dup_stats):
    """Noise floor from the Δ between two copies of the baseline."""
    if not dup_stats:
        return None
    return abs(dup_stats["delta"]) + (dup_stats["ci"][1] - dup_stats["ci"][0]) / 2


def holm(rows, alpha=0.05):
    """Mark each row's effect with a family-wise error of alpha over all rows of a report.

    An effect is a fidelity penalty: Δ > 0, beyond the noise floor, and significant after the
    Holm-Bonferroni correction of the one-sided bootstrap p-values. Without the correction a report
    of ~100 rows would flag several by chance (the clean A simulation flagged 2 of 105)."""
    idx = sorted((i for i, r in enumerate(rows) if r.get("p_worse") is not None), key=lambda i: rows[i]["p_worse"])
    m = len(idx)
    running = 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * rows[i]["p_worse"]))
        rows[i]["p_holm"] = running
    for r in rows:
        fl = r.get("floor")
        r["effect"] = bool(r.get("p_holm", 1.0) < alpha and r["delta"] > 0 and (fl is None or r["delta"] > fl))
    return rows
