"""Experiment S2: per-job dispatch cost of a parameterized circuit inside an IBM session
(Real-Hardware Experiments/S2-parametric-session.md).

The VQE/QAOA replay charges IBM's session baseline a fixed cost per optimizer step. Our ~1 s figure is
for ordinary jobs; S2 measures it for the way such workloads run on IBM: a session in which every step
submits the same parameterized circuit with new parameter values, waits for the result, then submits
the next one.

One ansatz (the replay's VQE-TFIM: 6 qubits, 2-layer hardware-efficient, RY/RZ + linear CZ), transpiled
once with its parameters free. A "param" job sends that ISA circuit with one parameter set; a "bound"
job sends the same ISA circuit with one parameter set already assigned. Every job gets a fresh set, so
no job repeats an earlier program. 100 shots per job: the shots take ~25 ms on fez, so a job's execution
span is almost entirely fixed cost.

  session   one IBM session, closed loop (each job is submitted only after the previous result arrived),
            in three blocks: 5 param, 5 bound, 5 param. Param jobs follow each other as in a VQE loop, so
            IBM can reuse a compiled parameterized program from one job to the next; linear drift cancels
            by comparing the bound block with the mean of the two param blocks; and the first job of the
            second param block, which follows bound jobs, shows whether they evicted that program.
            Closed as soon as the last result is in; max_time caps its billed wall-clock.
  job       after the session: 3 param + 1 bound job in job mode (no session, no batch), closed loop.
            Same day, same options: the reference for the ~1 s figure.
Scheduler timing is off (real users do not request it), as are dynamical decoupling and twirling.
The session comes first so that a plan without sessions stops the run before anything is spent.

Nothing is analyzed on the operator's side. fetch() writes results.json (counts, IBM timestamps,
execution spans), session.json and jobs.csv. On our side:
    python fidelity_ablation/param_session.py analyze DIR
"""
import csv
import json
import math
import os
import time

import common as C

MACHINE = "heron"
DEFAULT_BACKEND = "ibm_fez"
N_QUBITS, LAYERS = 6, 2
SHOTS = 100
SESSION_BLOCKS = [("param", 5), ("bound", 5), ("param", 5)]   # session jobs, in order
JOB_MODE_KINDS = ["param", "bound", "param", "param"]
OPT_LEVEL = 2
MAX_TIME_S = 120                                    # hard cap on the session's billed wall-clock
CLOSED_GAP_S = 2.0                                  # client round trip between closed-loop jobs, estimate only
SEED = 7
CSV_FIELDS = ["name", "mode", "kind", "order", "set", "job_id", "client_submit", "client_result",
              "created", "running", "finished", "span_start", "span_stop", "span_s", "usage_s"]


class NoSession(SystemExit):
    pass


# ---------------------------------------------------------------- build

def ansatz():
    from qiskit.circuit.library import efficient_su2
    qc = efficient_su2(N_QUBITS, su2_gates=["ry", "rz"], entanglement="linear", reps=LAYERS)
    qc.measure_all()
    qc.name = f"hea_n{N_QUBITS}_l{LAYERS}"
    return qc


def plan_jobs():
    """Every job in submission order. 'set' indexes the parameter sets; no two jobs share one."""
    jobs, k = [], 0
    for b, (kind, n) in enumerate(SESSION_BLOCKS):
        for i in range(n):
            jobs.append({"name": f"session_b{b}_{kind}_{i}", "mode": "session", "kind": kind, "block": b, "set": k})
            k += 1
    for i, kind in enumerate(JOB_MODE_KINDS):
        jobs.append({"name": f"job_{kind}_{i}", "mode": "job", "kind": kind, "set": k})
        k += 1
    return jobs


def build(backend, topology=None):
    """Transpile the ansatz once, draw the parameter sets, bind the 'bound' jobs, estimate the cost."""
    import numpy as np
    from qiskit import transpile
    isa = transpile(ansatz(), backend, optimization_level=OPT_LEVEL, seed_transpiler=0)
    params = list(isa.parameters)
    if not params:
        raise SystemExit("S2: the transpiled ansatz has no free parameters left")
    plan = plan_jobs()
    sets = np.random.default_rng(SEED).uniform(-math.pi, math.pi, (len(plan), len(params)))
    bound = {j["name"]: isa.assign_parameters(dict(zip(params, sets[j["set"]]))) for j in plan if j["kind"] == "bound"}
    placer = C.Placer(backend)
    default, _ = C.rep_delays(backend, MACHINE)
    est_job = C.cost_model(placer, MACHINE, SHOTS)
    probe = isa.assign_parameters(dict(zip(params, sets[0])))
    span, billed = est_job({"pubs": [(probe, {})], "rep_delay": default}, shots=SHOTS)
    n_sess = sum(1 for j in plan if j["mode"] == "session")
    n_job = len(plan) - n_sess
    est = math.ceil(n_sess * (span + CLOSED_GAP_S)) + n_job * billed
    layout = isa.layout.final_index_layout() if isa.layout else None
    manifest = {"experiment": "S2", "backend_model": backend.name, "machine": MACHINE, "mode": "session+job",
                "ansatz": ansatz().name, "num_parameters": len(params), "parameters": [p.name for p in params],
                "layout": layout, "opt_level": OPT_LEVEL, "shots": SHOTS, "max_time_s": MAX_TIME_S,
                "default_rep_delay": default, "plan": plan, "parameter_sets": sets.tolist(),
                "est_span_s": round(span, 3), "est_total_billed_s": est, "jobs": [],
                "compiled": {"depth": isa.depth(), "ops": dict(isa.count_ops())}}
    print(f"  S2: 1 session ({n_sess} closed-loop jobs) + {n_job} job-mode jobs, {len(params)} parameters, "
          f"estimated {est} s billed (session wall-clock + per job; session capped at {MAX_TIME_S} s)")
    return {"name": "S2", "isa": isa, "params": params, "bound": bound, "manifest": manifest, "est": est}


# ---------------------------------------------------------------- submit

def _save(out_dir, manifest):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str)


def _sampler(mode):
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    s = Sampler(mode=mode)
    s.options.dynamical_decoupling.enable = False
    s.options.twirling.enable_gates = False
    s.options.twirling.enable_measure = False
    return s                                  # scheduler timing deliberately left off


def submit(backend, out_dir, item, backend_name):
    """Session part, then job-mode part; every job closed loop. manifest.json is saved after every step,
    so an interruption loses nothing that was submitted."""
    from qiskit_ibm_runtime import Session
    m = dict(item["manifest"], backend=backend_name, created=time.strftime("%Y-%m-%d %H:%M:%S"), jobs=[])
    sets = m["parameter_sets"]

    def pub(spec):
        if spec["kind"] == "param":
            return (item["isa"], sets[spec["set"]])
        return (item["bound"][spec["name"]],)

    def step(sampler, spec):
        t = time.time()
        job = sampler.run([pub(spec)], shots=SHOTS)
        rec = {**spec, "job_id": job.job_id(), "order": len(m["jobs"]), "client_submit": t}
        m["jobs"].append(rec)
        _save(out_dir, m)
        print(f"submitted {spec['name']}: {job.job_id()}", flush=True)
        try:
            job.result()
        except Exception as e:  # noqa: BLE001 - failed or cancelled; recorded, fetch reports it
            rec["client_error"] = repr(e)
            print(f"  {spec['name']} did not finish: {e}", flush=True)
        rec["client_result"] = time.time()
        _save(out_dir, m)

    no_session = ("S2 needs session mode, which this IBM plan does not allow (the free Open plan has no "
                  "sessions). Nothing was submitted. Tell us; run 'python nighthawk.py pack' and send "
                  "nighthawk_all.tar.gz.")
    try:
        session = Session(backend=backend, max_time=MAX_TIME_S)
    except Exception as e:  # noqa: BLE001
        m["session_error"] = repr(e)
        _save(out_dir, m)
        raise NoSession(f"{no_session}\n  IBM said: {e}")
    m["session_id"] = session.session_id
    _save(out_dir, m)
    print(f"opened session {session.session_id} (closes after at most {MAX_TIME_S} s)", flush=True)
    try:
        sampler = _sampler(session)
        for spec in [j for j in m["plan"] if j["mode"] == "session"]:
            try:
                step(sampler, spec)
            except Exception as e:  # noqa: BLE001 - e.g. the session reached max_time
                m["session_stopped"] = repr(e)
                _save(out_dir, m)
                print(f"  session part stopped: {e}", flush=True)
                break
    finally:
        try:
            session.close()
            print(f"closed session {session.session_id}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  could not close the session ({e}); it closes by itself after its idle timeout", flush=True)
        m["session_closed"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save(out_dir, m)
    sampler = _sampler(backend)
    for spec in [j for j in m["plan"] if j["mode"] == "job"]:
        step(sampler, spec)


# ---------------------------------------------------------------- download (raw data only)

def fetch(service, out_dir):
    """Download every submitted job not yet in results.json; then write session.json and jobs.csv."""
    import shot_time as ST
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
        results[j["name"]] = {"pubs": [ST._counts(p) for p in res], **ST._timings(jb, res)}
        with open(rpath, "w") as f:
            json.dump(results, f, default=str)
        print(f"fetched {j['name']} span={results[j['name']].get('span_s')}", flush=True)
    if errors:
        with open(epath, "w") as f:
            json.dump(errors, f, indent=1)
    elif os.path.exists(epath):
        os.remove(epath)
    if m.get("session_id"):
        info = {"session_id": m["session_id"]}
        try:
            from qiskit_ibm_runtime import Session
            s = Session.from_id(m["session_id"], service)
            info["details"], info["usage_s"] = s.details(), s.usage()
        except Exception as e:  # noqa: BLE001
            info["error"] = repr(e)
        with open(os.path.join(out_dir, "session.json"), "w") as f:
            json.dump(info, f, indent=1, default=str)
    write_csv(out_dir, m, results)
    return m, results


def _usage(r):
    u = r.get("usage")
    if not isinstance(u, dict):
        return ""
    v = u.get("quantum_seconds", u.get("qpu_charge_time_seconds"))
    return "" if v is None else v


def write_csv(out_dir, m, results):
    rows = []
    for j in m["jobs"]:
        r = results.get(j["name"], {})
        rows.append({"name": j["name"], "mode": j["mode"], "kind": j["kind"], "order": j["order"], "set": j["set"],
                     "job_id": j["job_id"], "client_submit": j.get("client_submit", ""),
                     "client_result": j.get("client_result", ""), "created": r.get("created", ""),
                     "running": r.get("running", ""), "finished": r.get("finished", ""),
                     "span_start": r.get("span_start", ""), "span_stop": r.get("span_stop", ""),
                     "span_s": r.get("span_s", ""), "usage_s": _usage(r)})
    with open(os.path.join(out_dir, "jobs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def billed_s(out_dir):
    """Session usage plus the job-mode jobs' usage, for the operator's status line."""
    tot = 0
    sp = os.path.join(out_dir, "session.json")
    if os.path.exists(sp):
        tot += json.load(open(sp)).get("usage_s") or 0
    rp = os.path.join(out_dir, "results.json")
    if os.path.exists(rp):
        m = json.load(open(os.path.join(out_dir, "manifest.json")))
        mode = {j["name"]: j["mode"] for j in m["jobs"]}
        res = json.load(open(rp))
        tot += sum((_usage(r) or 0) for k, r in res.items() if mode.get(k) == "job")
    return tot


# ---------------------------------------------------------------- local rehearsal

def simulate(item, out_dir, backend, backend_name, seed=11):
    """Write the files a real run would, with made-up timings (cost-model span, a cold first job, a
    slightly cheaper param path). The numbers exercise the pipeline and the analysis only."""
    import numpy as np
    from datetime import datetime, timedelta, timezone
    rng = np.random.default_rng(seed)
    m = dict(item["manifest"], backend=backend_name, session_id="simulated", simulated=True,
             created=time.strftime("%Y-%m-%d %H:%M:%S"), jobs=[])
    t0 = t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    results, first = {}, {"session": True, "job": True}
    for k, spec in enumerate(m["plan"]):
        cold = first[spec["mode"]] or spec["mode"] == "job"
        first[spec["mode"]] = False
        gap = CLOSED_GAP_S * (0.8 + 0.4 * rng.random()) + (30.0 if spec["mode"] == "job" else 0.0)
        span = m["est_span_s"] * (0.9 if spec["kind"] == "param" else 1.0) * (1 + 0.03 * rng.standard_normal())
        span += 2.5 if cold else 0.0
        start = t + timedelta(seconds=gap)
        stop = start + timedelta(seconds=span)
        t = stop
        m["jobs"].append({**spec, "job_id": "simulated", "order": k, "client_submit": start.timestamp() - 0.4,
                          "client_result": stop.timestamp() + 0.4})
        results[spec["name"]] = {"pubs": [], "span_s": span, "span_start": start.isoformat(),
                                 "span_stop": stop.isoformat(), "created": (start - timedelta(seconds=0.3)).isoformat(),
                                 "running": start.isoformat(), "finished": stop.isoformat(),
                                 "usage": {"quantum_seconds": math.ceil(span + 0.6)}, "simulated": True}
        if spec["mode"] == "session" and m["plan"][k + 1]["mode"] == "job":
            sess_end = t
    _save(out_dir, m)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, default=str)
    with open(os.path.join(out_dir, "session.json"), "w") as f:
        json.dump({"session_id": "simulated", "usage_s": math.ceil((sess_end - t0).total_seconds()),
                   "simulated": True}, f)
    write_csv(out_dir, m, results)
    return m


# ---------------------------------------------------------------- analysis (our side)

def analyze(out_dir):
    """Per-job fixed cost (execution span minus the shots' own time, ~25 ms) per session block and per mode
    and kind, with the first job of each session block reported on its own; drift between the param blocks;
    the bound block against the param blocks; whether the bound jobs evicted the compiled program; the QPU
    idle time between closed-loop jobs; the client's turnaround; and the decision rule of the writeup."""
    import numpy as np
    from datetime import datetime
    m = json.load(open(os.path.join(out_dir, "manifest.json")))
    res = json.load(open(os.path.join(out_dir, "results.json")))
    ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    shot_s = SHOTS * C.COST[MACHINE]["ref_shot"]
    rows, prev = [], {}
    for j in sorted(m["jobs"], key=lambda j: j["order"]):
        r = res.get(j["name"])
        if not r or r.get("span_s") in (None, ""):
            continue
        row = {"name": j["name"], "mode": j["mode"], "kind": j["kind"], "fixed_s": float(r["span_s"]) - shot_s,
               "turnaround_s": j["client_result"] - j["client_submit"] if j.get("client_result") else None,
               "idle_before_s": None}
        p = prev.get(j["mode"])
        if p is not None and r.get("span_start") and p.get("span_stop"):
            row["idle_before_s"] = ts(r["span_start"]) - ts(p["span_stop"])
        prev[j["mode"]] = r
        rows.append(row)
    out = {}
    blocks = {}
    for j in m["jobs"]:
        blocks[j["name"]] = j.get("block")
    for row in rows:
        row["block"] = blocks.get(row["name"])
    seen = set()
    for row in rows:                      # session: the first job of every block is reported on its own
        key = (row["mode"], row["block"]) if row["mode"] == "session" else None
        row["first"] = key is not None and key not in seen
        if key is not None:
            seen.add(key)
    f = lambda v, w=8: f"{v:>{w}.3f}" if v is not None else f"{'-':>{w}}"
    med = lambda xs: float(np.median(xs)) if xs else None

    def stats(grp, steady):
        idle = [r["idle_before_s"] for r in grp if r["idle_before_s"] is not None]
        turn = [r["turnaround_s"] for r in grp if r["turnaround_s"] is not None]
        return {"median_s": med(steady), "min_s": min(steady) if steady else None,
                "max_s": max(steady) if steady else None, "n": len(steady),
                "idle_median_s": med(idle), "turnaround_median_s": med(turn)}

    print(f"S2 on {m.get('backend')}: {len(rows)} of {len(m['jobs'])} jobs with timings; "
          f"fixed cost = execution span - {shot_s * 1e3:.0f} ms of shots")
    print(f"{'group':<22}{'first job':>10}{'median':>9}{'min':>8}{'max':>8}{'n':>4}{'idle before':>13}{'turnaround':>12}")
    sess = [r for r in rows if r["mode"] == "session"]
    for b in sorted({r["block"] for r in sess}):
        grp = [r for r in sess if r["block"] == b]
        st = stats(grp, [r["fixed_s"] for r in grp if not r["first"]])
        st["first_s"] = grp[0]["fixed_s"] if grp[0]["first"] else None
        out[f"session_block{b}_{grp[0]['kind']}"] = st
        print(f"{'session block ' + str(b) + ' ' + grp[0]['kind']:<22}{f(st['first_s'], 10)}{f(st['median_s'], 9)}"
              f"{f(st['min_s'])}{f(st['max_s'])}{st['n']:>4}{f(st['idle_median_s'], 13)}{f(st['turnaround_median_s'], 12)}")
    for mode, kind in (("session", "param"), ("session", "bound"), ("job", "param"), ("job", "bound")):
        grp = [r for r in rows if r["mode"] == mode and r["kind"] == kind]
        if not grp:
            continue
        st = stats(grp, [r["fixed_s"] for r in grp if not r["first"]])
        out[f"{mode}_{kind}"] = st
        label = f"{mode} {kind}" + (" (all blocks)" if mode == "session" else "")
        print(f"{label:<22}{f(None, 10)}{f(st['median_s'], 9)}{f(st['min_s'])}{f(st['max_s'])}{st['n']:>4}"
              f"{f(st['idle_median_s'], 13)}{f(st['turnaround_median_s'], 12)}")
    print("(session: medians exclude the first job of each block; job mode: every job, since each one starts\n"
          " after the device ran other users' jobs)")
    p0, b1, p2 = (out.get(f"session_block{i}_{k}", {}) for i, k in ((0, "param"), (1, "bound"), (2, "param")))
    if p0.get("median_s") is not None and p2.get("median_s") is not None:
        out["drift_param_blocks_s"] = p2["median_s"] - p0["median_s"]
        print(f"drift: second param block - first = {out['drift_param_blocks_s']:+.3f} s")
        if b1.get("median_s") is not None:
            out["bound_minus_param_s"] = b1["median_s"] - (p0["median_s"] + p2["median_s"]) / 2
            print(f"bound block - mean of the param blocks = {out['bound_minus_param_s']:+.3f} s (linear drift cancels)")
        if p2.get("first_s") is not None:
            out["param_after_bound_extra_s"] = p2["first_s"] - p2["median_s"]
            print(f"first param job after the bound block - rest of its block = {out['param_after_bound_extra_s']:+.3f} s "
                  f"(if clearly positive, the bound jobs evicted the compiled parameterized program)")
    if p0.get("first_s") is not None:
        print(f"first job of the session: {p0['first_s']:.3f} s (cold start, if any)")
    sp = os.path.join(out_dir, "session.json")
    if os.path.exists(sp):
        out["session_usage_s"] = json.load(open(sp)).get("usage_s")
        print(f"session billed: {out['session_usage_s']} s")
    sp_, jp = out.get("session_param", {}).get("median_s"), out.get("job_param", {}).get("median_s")
    if sp_ is not None and jp:
        ratio = sp_ / jp
        if abs(ratio - 1) <= 0.2:
            decision = f"session within 20% of job mode ({ratio:.2f}x): the replay uses one value, measured in both modes"
        elif ratio < 1:
            decision = f"session clearly smaller ({ratio:.2f}x): the replay's session baseline uses the session value"
        else:
            decision = f"session larger ({ratio:.2f}x): use the measured session value and report it"
        sb = out.get("session_bound", {}).get("median_s")
        if sb:
            decision += f"; param vs bound in the session: {sp_ / sb:.2f}x"
        out["decision"] = decision
        print("decision:", decision)
    out["rows"] = rows
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["analyze"])
    p.add_argument("dir")
    a = p.parse_args()
    analyze(a.dir)


if __name__ == "__main__":
    main()
