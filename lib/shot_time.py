"""Experiment S1: shot-duration spread on Nighthawk (Real-Hardware Experiments/S1-shot-duration-spread.md).

One batch (any plan; billed per job), all jobs submitted at once:
  sweep     5 circuits x {1,000, 25,000, 50,000, 100,000} shots, in shuffled order: per-shot time per
            circuit, and the fixed per-job cost in batch mode from the fit's intercept. Four points per
            circuit leave two degrees of freedom per line, so a slow job (for example a cold start on
            whichever job IBM runs first; a batch does not promise an order) shows as an outlier and can
            be dropped without losing the circuit
  workload  one job holding the paper's 49 workload circuits at 100 shots each: every program's
            compiled schedule (scheduler timing is on for every job)
Session-mode dispatch is experiment S2 (param_session.py), not S1.

Circuits are compiled at optimization level 2, Qiskit's default, as in the paper's runs.

Nothing is analyzed here. fetch() writes raw data: results.json (counts, IBM timestamps, execution
spans), schedules/, and jobs.csv in the format of ibm_dispatch_overhead.py, so on our side
`python ibm_dispatch_overhead.py fit DIR` fits the sweep (rows with rep -1 are not fitted).
"""
import csv
import json
import math
import os
import random
import time

import common as C

# compiled lengths on phoenix incl. readout (Dec 4, our scheduler): 2.1, 6.7, 17, 40, 153 us -- roughly even on a log
# scale across the workload's 1.4-153 us, so its longest circuit is measured rather than extrapolated
SWEEP = ["adder_n4", "qaoa_n6", "bigadder_n18", "sat_n11", "square_root_n18"]
SWEEP_SHOTS = [1000, 25000, 50000, 100000]
WORKLOAD_SHOTS = 100
OPT_LEVEL = 2
# the paper's fidelity and throughput workload (benchmark_common.py: QASMBench small + medium, 18 excluded)
WORKLOAD = [
    "dnn_n2", "deutsch_n2", "grover_n2", "quantumwalks_n2", "iswap_n2", "fredkin_n3", "teleportation_n3",
    "wstate_n3", "toffoli_n3", "linearsolver_n3", "basis_change_n3", "qaoa_n3", "qft_n4", "bell_n4", "hs4_n4",
    "qrng_n4", "variational_n4", "adder_n4", "vqe_n4", "basis_trotter_n4", "cat_state_n4", "lpn_n5",
    "error_correctiond3_n5", "qec_en_n5", "qaoa_n6", "simon_n6", "dnn_n8", "bb84_n8", "ising_n10",
    "sat_n11", "seca_n11", "gcm_n13", "multiply_n13", "bv_n14", "qf21_n15", "multiplier_n15", "dnn_n16",
    "qec9xz_n17", "qft_n18", "square_root_n18", "bigadder_n18", "bv_n19", "qram_n20", "cat_state_n22",
    "ghz_state_n23", "swap_test_n25", "knn_n25", "ising_n26", "wstate_n27"]
ALL_PROGRAMS = sorted(set(SWEEP) | set(WORKLOAD))
CSV_FIELDS = ["circuit", "shots", "rep", "job_id", "span_s", "usage_s", "wall_s", "created", "running", "finished",
              "span_start", "span_stop", "status", "sched_cycles", "readout_cycles",
              "phase", "order", "n_circuits", "client_submit", "client_result"]


# ---------------------------------------------------------------- build

def plan_jobs(seed=0):
    """Every job of the batch in submission order: (name, phase, circuits, shots)."""
    sweep = [(c, s) for c in SWEEP for s in SWEEP_SHOTS]
    random.Random(seed).shuffle(sweep)   # so drift is not correlated with circuit or shot count
    jobs = [(f"sweep_{c}_s{s}", "sweep", [c], s) for c, s in sweep]
    jobs += [("workload", "workload", list(WORKLOAD), WORKLOAD_SHOTS)]
    return [{"name": n, "phase": p, "circuits": cs, "shots": s} for n, p, cs, s in jobs]


def build(backend, topology=None):
    """Compile every circuit for `backend` and estimate the batch's billed seconds."""
    from qiskit import transpile
    names = ALL_PROGRAMS
    logical = [C.qasmbench(n) for n in names]
    isa = transpile(logical, backend, optimization_level=OPT_LEVEL, seed_transpiler=0)
    circs = dict(zip(names, isa))
    for n, c in circs.items():
        c.name = n
    placer = C.Placer(backend)
    default, _ = C.rep_delays(backend, "nighthawk")
    est_job = C.cost_model(placer, "nighthawk", 1000)
    plan = plan_jobs()
    spans, est = {}, 0
    for j in plan:
        spans[j["name"]], billed = est_job({"pubs": [(circs[c], {}) for c in j["circuits"]], "rep_delay": default},
                                           shots=j["shots"])
        est += billed
    dead, off = C.defects(backend.target, topology)
    manifest = {"experiment": "S1", "backend_model": backend.name, "machine": "nighthawk", "mode": "batch",
                "opt_level": OPT_LEVEL, "default_rep_delay": default,
                "dead_qubits": sorted(dead), "disabled_couplers": sorted(off), "plan": plan, "jobs": [],
                "est_span_s": {k: round(v, 3) for k, v in spans.items()}, "est_total_billed_s": est,
                "workload": WORKLOAD, "sweep": SWEEP, "sweep_shots": SWEEP_SHOTS,
                "compiled": {n: {"num_qubits": len({c.find_bit(q).index for i in c.data for q in i.qubits}),
                                 "depth": c.depth(), "ops": dict(c.count_ops())} for n, c in circs.items()}}
    n_circ = sum(len(j["circuits"]) for j in plan)
    print(f"  S1: 1 batch, {len(plan)} jobs, {n_circ} circuits, estimated {est} s billed")
    return {"name": "S1", "circs": circs, "manifest": manifest, "est": est}


# ---------------------------------------------------------------- submit (one batch)

def _save(out_dir, manifest):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)


def submit(backend, out_dir, item, backend_name):
    """Submit every job in one batch without waiting. Saves manifest.json after every submission."""
    import ibm_schedule_timing
    from qiskit_ibm_runtime import Batch
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    circs = item["circs"]
    m = dict(item["manifest"], backend=backend_name, created=time.strftime("%Y-%m-%d %H:%M:%S"), jobs=[])
    with Batch(backend=backend) as batch:
        sampler = Sampler(mode=batch)
        sampler.options.dynamical_decoupling.enable = False
        sampler.options.twirling.enable_gates = False
        sampler.options.twirling.enable_measure = False
        ibm_schedule_timing.enable(sampler)
        for spec in m["plan"]:
            t = time.time()
            job = sampler.run([circs[c] for c in spec["circuits"]], shots=spec["shots"])
            m["jobs"].append({**spec, "job_id": job.job_id(), "order": len(m["jobs"]), "client_submit": t})
            _save(out_dir, m)
            print(f"submitted {spec['name']} ({len(spec['circuits'])} circuit(s), {spec['shots']} shots): "
                  f"{job.job_id()}", flush=True)
        m["batch_id"] = batch.session_id
    _save(out_dir, m)


# ---------------------------------------------------------------- download (raw data only)

def _timings(job, res):
    out = {}
    try:
        sp = res.metadata["execution"]["execution_spans"]
        out.update(span_s=float(sp.duration), span_start=sp.start.isoformat(), span_stop=sp.stop.isoformat())
    except Exception:  # noqa: BLE001
        pass
    try:
        met = job.metrics()
        out["metrics"] = met
        ts = met.get("timestamps", {})
        out.update(created=ts.get("created") or "", running=ts.get("running") or "", finished=ts.get("finished") or "")
        out["usage"] = met.get("usage")
    except Exception:  # noqa: BLE001
        pass
    return out


def _counts(pub):
    out = {}
    for name in pub.data.keys():
        v = getattr(pub.data, name)
        if hasattr(v, "get_counts"):
            out[name] = v.get_counts()
    return out


def fetch(service, out_dir):
    """Download every submitted job not yet in results.json; then rewrite jobs.csv."""
    import ibm_schedule_timing
    m = json.load(open(os.path.join(out_dir, "manifest.json")))
    rpath, epath = os.path.join(out_dir, "results.json"), os.path.join(out_dir, "errors.json")
    results = json.load(open(rpath)) if os.path.exists(rpath) else {}
    errors = {}
    for j in m["jobs"]:
        if j["name"] in results:
            continue
        jb = None
        try:
            jb = service.job(j["job_id"])
            res = jb.result()
        except Exception as e:  # noqa: BLE001
            try:
                status = str(jb.status()) if jb is not None else "not found"
            except Exception:  # noqa: BLE001
                status = "unknown"
            errors[j["name"]] = {"job_id": j["job_id"], "status": status, "error": repr(e)}
            print(f"FAILED {j['name']} ({j['job_id']}): {status}: {e}", flush=True)
            continue
        entry = {"pubs": [_counts(p) for p in res], **_timings(jb, res)}
        entry["schedule"] = ibm_schedule_timing.save(res, os.path.join(out_dir, "schedules"), prefix=j["name"])
        results[j["name"]] = entry
        with open(rpath, "w") as f:
            json.dump(results, f, default=str)
        print(f"fetched {j['name']} span={entry.get('span_s')}", flush=True)
    if errors:
        with open(epath, "w") as f:
            json.dump(errors, f, indent=1)
    elif os.path.exists(epath):
        os.remove(epath)
    write_csv(out_dir, m, results)
    return m, results


def write_csv(out_dir, m, results):
    rows = []
    for j in m["jobs"]:
        r = results.get(j["name"], {})
        sched = [s for s in (r.get("schedule") or []) if s]
        usage = (r.get("usage") or {}).get("quantum_seconds") if isinstance(r.get("usage"), dict) else None
        wall = ""
        if r.get("running") and r.get("finished"):
            from datetime import datetime
            t0 = datetime.fromisoformat(r["running"].replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(r["finished"].replace("Z", "+00:00"))
            wall = (t1 - t0).total_seconds()
        rows.append({"circuit": j["circuits"][0] if len(j["circuits"]) == 1 else j["name"], "shots": j["shots"],
                     "rep": 0 if j["phase"] == "sweep" else -1, "job_id": j["job_id"],
                     "span_s": r.get("span_s", ""), "usage_s": usage if usage is not None else "", "wall_s": wall,
                     "created": r.get("created", ""), "running": r.get("running", ""), "finished": r.get("finished", ""),
                     "span_start": r.get("span_start", ""), "span_stop": r.get("span_stop", ""),
                     "status": "DONE" if r else "MISSING",
                     "sched_cycles": sched[0].get("duration_cycles", "") if len(sched) == 1 else "",
                     "readout_cycles": sched[0].get("readout_cycles", "") if len(sched) == 1 else "",
                     "phase": j["phase"], "order": j["order"], "n_circuits": len(j["circuits"]),
                     "client_submit": j.get("client_submit", ""), "client_result": j.get("client_result", "")})
    with open(os.path.join(out_dir, "jobs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- local rehearsal

def simulate(item, out_dir, backend, backend_name, seed=11):
    """Write the same files a real batch would, with timings from the cost model and schedules from our
    own scheduler. The numbers exercise the pipeline only."""
    import numpy as np
    from datetime import datetime, timedelta, timezone
    rng = np.random.default_rng(seed)
    m = dict(item["manifest"], backend=backend_name, batch_id="simulated", simulated=True,
             created=time.strftime("%Y-%m-%d %H:%M:%S"), jobs=[])
    placer = C.Placer(backend)
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    results = {}
    for k, spec in enumerate(m["plan"]):
        t += timedelta(seconds=0.5 * (0.8 + 0.4 * rng.random()))
        span = m["est_span_s"][spec["name"]] * (1 + 0.02 * rng.standard_normal())
        start, stop = t, t + timedelta(seconds=span)
        t = stop
        m["jobs"].append({**spec, "job_id": "simulated", "order": k, "client_submit": start.timestamp() - 0.3,
                          "client_result": stop.timestamp() + 0.4})
        sched = []
        os.makedirs(os.path.join(out_dir, "schedules"), exist_ok=True)
        for i, c in enumerate(spec["circuits"]):
            rows = placer.timeline(item["circs"][c], "alap")
            path = os.path.join(out_dir, "schedules", f"{spec['name']}_pub{i}.txt")
            with open(path, "w") as f:
                for name, qs, st, dur in rows:
                    for q in qs:
                        f.write(f"main,{name}_{'_'.join(map(str, qs))},Qubit {q},{placer.to_dt(st)},{placer.to_dt(dur)},play\n")
            end = max((placer.to_dt(st + d) for _, _, st, d in rows), default=0)
            sched.append({"file": path, "duration_cycles": end, "simulated": True})
        results[spec["name"]] = {"pubs": [], "span_s": span, "span_start": start.isoformat(), "span_stop": stop.isoformat(),
                                 "created": start.isoformat(), "running": start.isoformat(), "finished": stop.isoformat(),
                                 "usage": {"quantum_seconds": math.ceil(span)}, "schedule": sched, "simulated": True}
    _save(out_dir, m)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, default=str)
    write_csv(out_dir, m, results)
    return m
