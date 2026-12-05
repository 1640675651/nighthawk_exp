"""Order of the PUBs inside one shot, for jobs with more than two PUBs.

The fez preflight showed two PUBs interleave shot by shot in reversed list order. A and N1 jobs hold
6-8 PUBs and their analysis labels each victim by the PUB that runs just before it, so the full
order matters (reversed, listed, or something else such as a rotation).

One job of n PUBs (default 6, the length of N1's jobs) on `groups` x n good qubits, with IBM's reset
between shots off (init_qubits=False) and the minimum rep_delay:
    PUB j: X on qubit j of every group, then measure every qubit
Qubit j changes only when PUB j runs, so PUB i reads the new value of qubit j if it runs after PUB j
in the same shot, and the value left from the previous shot if it runs before it:
    after[i][j] = fraction of shots with bit_i[k][q_j] == bit_j[k][q_j]     (~1 after, ~0 before)
Each PUB's rank is the number of PUBs it runs after; sorting by rank gives the order in a shot.
Needs the per-shot bitstrings in execution order (the fez preflight showed that is what SamplerV2 returns).

Cost: shots x n PUBs of ~1-2 us circuits; ~3 s billed on chicago at 1000 shots.
"""
import json
import os
import time

import numpy as np

HI, LO = 0.75, 0.25


def pick_qubits(target, dead, k):
    """The k qubits with the lowest readout + X error, skipping dead ones."""
    scored = []
    for key, props in target["measure"].items():
        q = key[0]
        x = target["x"].get(key) if "x" in target.operation_names else None
        if q in dead or props is None or props.error is None or x is None or x.error is None:
            continue
        scored.append((props.error + x.error, q))
    scored.sort()
    if len(scored) < k:
        raise SystemExit(f"only {len(scored)} usable qubits for the order test; need {k}")
    return sorted(q for _, q in scored[:k])


def build(target, dead, n_pubs=6, groups=4):
    """n_pubs circuits; qubit index g*n_pubs + j of the register belongs to PUB j in group g."""
    from qiskit import ClassicalRegister, QuantumCircuit
    qs = pick_qubits(target, dead, n_pubs * groups)
    circs = []
    for j in range(n_pubs):
        c = QuantumCircuit(target.num_qubits, name=f"order_pub{j}")
        cr = ClassicalRegister(len(qs), "c")
        c.add_register(cr)
        for g in range(groups):
            c.x(qs[g * n_pubs + j])
        c.barrier(qs)
        c.measure(qs, list(cr))
        circs.append(c)
    return circs, {"qubits": qs, "n_pubs": n_pubs, "groups": groups}


def analyze(bits, n_pubs, groups):
    """bits: list over PUBs of (shots, n_pubs*groups) 0/1 arrays in shot order."""
    n = n_pubs
    after = np.zeros((n, n))
    alt = np.zeros(n)
    for j in range(n):
        cols = [g * n + j for g in range(groups)]
        own = bits[j][:, cols]
        alt[j] = float(np.mean(own[1:] != own[:-1]))
        for i in range(n):
            if i != j:
                after[i, j] = float(np.mean(bits[i][:, cols] == own))
    decisive = all(a > HI or a < LO for i in range(n) for j in range(n) if i != j for a in [after[i, j]])
    rank = [int(sum(after[i, j] > 0.5 for j in range(n) if j != i)) for i in range(n)]
    order = sorted(range(n), key=lambda i: rank[i])
    if min(alt) < 0.5:
        # a PUB's own qubit should flip every shot; relaxation between shots lowers this to ~0.8 on fez,
        # a reset between shots sends it to ~0
        verdict = "reset_applied_or_unclear"
    elif not decisive or sorted(rank) != list(range(n)):
        verdict = "unclear"
    elif order == list(range(n)):
        verdict = "listed"
    elif order == list(range(n))[::-1]:
        verdict = "reversed"
    else:
        verdict = "other"
    pred = {order[k]: order[k - 1] for k in range(n)}   # cyclic: the first PUB follows the last of the previous shot
    return {"verdict": verdict, "order_in_shot": order, "predecessor": pred, "rank": rank,
            "after": after.round(3).tolist(), "alt_own": alt.round(3).tolist()}


# ---------------------------------------------------------------- IBM

def submit(backend, out_dir, shots=1000, n_pubs=6, groups=4, dead=()):
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    os.makedirs(out_dir, exist_ok=True)
    circs, info = build(backend.target, set(dead), n_pubs, groups)
    conf = backend.configuration()
    rep_delay = float(conf.rep_delay_range[0])
    sampler = Sampler(mode=backend)
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    sampler.options.execution.init_qubits = False
    sampler.options.execution.rep_delay = rep_delay
    job = sampler.run(circs, shots=shots)
    m = {"experiment": "pub_order", "backend": backend.name, "job_id": job.job_id(), "shots": shots,
         "rep_delay": rep_delay, "init_qubits": False, "submitted": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(f"submitted pub_order: {job.job_id()}", flush=True)
    return m


def fetch(service, out_dir, analyze_now=True):
    """Save the per-shot bitstrings of every PUB (in shot order); with analyze_now also the analysis."""
    mpath, rpath = os.path.join(out_dir, "manifest.json"), os.path.join(out_dir, "results.json")
    if not os.path.exists(mpath) or os.path.exists(rpath):
        return None
    m = json.load(open(mpath))
    try:
        jb = service.job(m["job_id"])
        res = jb.result()
    except Exception as e:  # noqa: BLE001
        print(f"FAILED pub_order ({m['job_id']}): {e}", flush=True)
        with open(os.path.join(out_dir, "errors.json"), "w") as f:
            json.dump({"pub_order": {"job_id": m["job_id"], "error": repr(e)}}, f, indent=1)
        return None
    r = {"bitstrings": [pub.data.c.get_bitstrings() for pub in res]}
    try:   # the order the result itself reports, to compare with the measured one
        r["span_order"] = [int(k) for k in list(res.metadata["execution"]["execution_spans"])[0]._data_slices]
    except Exception:  # noqa: BLE001
        r["span_order"] = None
    try:
        r["usage"] = jb.metrics().get("usage")
    except Exception:  # noqa: BLE001
        pass
    with open(rpath, "w") as f:
        json.dump(r, f)
    print(f"fetched pub_order usage={r.get('usage')}", flush=True)
    return report(out_dir) if analyze_now else None


def report(out_dir):
    m = json.load(open(os.path.join(out_dir, "manifest.json")))
    r = json.load(open(os.path.join(out_dir, "results.json")))
    bits = [np.array([[int(b) for b in s[::-1]] for s in pub]) for pub in r["bitstrings"]]   # column c = clbit c
    rep = analyze(bits, m["n_pubs"], m["groups"])
    rep["span_order"] = r.get("span_order")
    rep["matches_span_order"] = rep["span_order"] == rep["order_in_shot"] if rep["span_order"] else None
    print(f"PUB order in a shot: {rep['verdict']} {rep['order_in_shot']}; "
          f"order in the result's metadata: {rep['span_order']} (match: {rep['matches_span_order']})")
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    return rep


# ---------------------------------------------------------------- self-test

def simulate(order, shots=1000, n=6, groups=4, readout_err=0.02, decay=0.03, reset=False, seed=0):
    """Per-shot bits for execution order `order` (a permutation of PUB indices)."""
    rng = np.random.default_rng(seed)
    nq = n * groups
    state = np.zeros(nq, dtype=int)
    bits = [np.zeros((shots, nq), dtype=int) for _ in range(n)]
    for k in range(shots):
        if reset:
            state[:] = 0
        for j in order:
            state[[g * n + j for g in range(groups)]] ^= 1
            state &= ~((rng.random(nq) < decay) & (state == 1))
            bits[j][k] = state ^ (rng.random(nq) < readout_err)
    return bits


def selftest():
    n = 6
    cases = [(list(range(n))[::-1], {}, "reversed"), (list(range(n)), {}, "listed"),
             ([2, 3, 4, 5, 0, 1], {}, "other"), (list(range(n))[::-1], {"readout_err": 0.06, "decay": 0.02}, "reversed"),
             (list(range(n))[::-1], {"reset": True}, "reset_applied_or_unclear")]
    ok = True
    for order, kw, want in cases:
        rep = analyze(simulate(order, n=n, **kw), n, 4)
        good = rep["verdict"] == want and (want.startswith("reset") or rep["order_in_shot"] == order)
        ok &= good
        print(f"  order {order} {kw!s:<36} -> {rep['verdict']:<24} {rep['order_in_shot']} {'ok' if good else 'FAIL'}")
    return ok


def main():
    """python fidelity_ablation/pub_order.py selftest
    python fidelity_ablation/pub_order.py run   --backend ibm_fez [--n-pubs 6 8] [--shots 1000] [--env .env]
    python fidelity_ablation/pub_order.py fetch --backend ibm_fez OUT_DIR ...
    python fidelity_ablation/pub_order.py report OUT_DIR ...     # analyze downloaded results, no IBM access"""
    import argparse
    import sys
    p = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["selftest", "run", "fetch", "report"])
    p.add_argument("dirs", nargs="*")
    p.add_argument("--backend", default="ibm_fez")
    p.add_argument("--env", default=None)
    p.add_argument("--n-pubs", type=int, nargs="+", default=[6], help="one job per value")
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--shots", type=int, default=1000)
    a = p.parse_args()
    if a.mode == "selftest":
        return 0 if selftest() else 1
    if a.mode == "report":
        for d in a.dirs:
            print(d)
            report(d)
        return 0
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common as C
    env = a.env or (".env.paid" if C.machine_of(a.backend) == "nighthawk" else ".env")
    service, backend = C.real_backend(a.backend, env)
    dirs = a.dirs
    if a.mode == "run":
        dead, _ = C.defects(backend.target)
        dirs = []
        for n in a.n_pubs:
            d = os.path.join(C.ROOT, "results", "fidelity_ablation",
                             f"pub_order_{a.backend}_{n}pubs_{time.strftime('%Y%m%d')}")
            submit(backend, d, shots=a.shots, n_pubs=n, groups=a.groups, dead=dead)
            dirs.append(d)
    for d in dirs:
        print(d)
        if fetch(service, d) is None and os.path.exists(os.path.join(d, "results.json")):
            report(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
