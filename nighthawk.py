"""Nighthawk (and one Heron) fidelity experiments: one script to run each experiment and produce its deliverable.

    python nighthawk.py selftest          offline install check, no IBM account needed
    python nighthawk.py run pre-n1        -> pre-N1.tar.gz       pretest for N1
    python nighthawk.py run pre-n2n3      -> pre-N2N3.tar.gz     pretest for N2 and N3
    python nighthawk.py run n1            -> N1.tar.gz           after we confirm pre-N1
    python nighthawk.py run n2n3          -> N2N3.tar.gz         after we confirm pre-N2N3 (N2 rides in N3's jobs)
    python nighthawk.py run n3-repeat     -> N3-repeat.tar.gz    at least 20 hours after n2n3
    python nighthawk.py run s1            -> S1.tar.gz           shot durations (any time)
    python nighthawk.py run a             -> A.tar.gz            time interleaving on Heron (ibm_fez; any time)
    python nighthawk.py run s2            -> S2.tar.gz           dispatch cost of a parameterized circuit in
                                                                 an IBM session (ibm_fez; not while A runs)
    python nighthawk.py sim n1            -> N1-SIM.tar.gz       the same run on a local simulator: no IBM
                                                                 account, no cost (any run name, or "all")
    python nighthawk.py resume            finish the download of an interrupted run
    python nighthawk.py status            what has been submitted, downloaded, failed and billed
    python nighthawk.py check             connect to IBM, build every run, print the cost; submits nothing
    python nighthawk.py pack              -> nighthawk_all.tar.gz, everything so far (for troubleshooting)

Every run asks you to type yes before it submits, and writes its deliverable once every result is
downloaded. Nothing is analyzed here: the script only submits, downloads and stores. See README.md.
"""
import argparse
import glob
import json
import os
import platform
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
RESULTS = os.path.join(HERE, "results")
BACKEND = "ibm_phoenix"   # the Nighthawk runs; --backend ibm_chicago selects the other Nighthawk

# What each run submits. items: (experiment, its arguments (lib/exp_*.py), limit on its estimated billed
# seconds); ORDER is the circuit-order job (lib/pub_order.py). A much larger estimate than the limit means
# something changed on the machine, and the script refuses to submit.
#   file   name of the deliverable (<file>.tar.gz), written when every result of the run is downloaded
#   needs  a run whose deliverable must exist first (we confirm its results before this one is run)
#   after  (run, hours): this run repeats part of that one on a different calibration
#   backend  the machine, when it is not the Nighthawk one (BACKEND)
# S1 (lib/shot_time.py) is one batch. S2 (lib/param_session.py) runs one IBM session, which needs a plan
# with session mode, then a few job-mode jobs.
# A (lib/exp_a.py) runs on Heron without its rep_delay sweep: the main jobs and the positive control.
RUNS = {
    "pre-n1": {"file": "pre-N1", "items": [("ORDER", [], 10)]},
    "pre-n2n3": {"file": "pre-N2N3", "items": [("T", [], 10)]},
    "n1": {"file": "N1", "items": [("N1", [], 70)], "needs": "pre-n1"},
    "n2n3": {"file": "N2N3", "items": [("N3", [], 140)], "needs": "pre-n2n3"},
    "n3-repeat": {"file": "N3-repeat", "after": ("n2n3", 20),
                  "items": [("N3", ["--conditions", "n3_2", "n3_6", "--victim-cells", "1"], 45)]},
    "s1": {"file": "S1", "items": [("S1", [], 180)]},
    "a": {"file": "A", "backend": "ibm_fez", "items": [("A", ["--no-sweep"], 260)]},
    "s2": {"file": "S2", "backend": "ibm_fez", "items": [("S2", [], 130)]},
}
SPECIAL = ("S1", "S2")   # experiments with their own build / submit / fetch / simulate (not common.py jobs)


def backend_of(run):
    return RUNS[run].get("backend", BACKEND)


def deliverable(run):
    return os.path.join(HERE, RUNS[run]["file"] + ".tar.gz")


class Tee:
    def __init__(self, path, stream):
        self.f, self.s = open(path, "a"), stream

    def write(self, x):
        self.s.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.s.flush()
        self.f.flush()


def log_to(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sys.stdout = Tee(path, sys.__stdout__)
    sys.stderr = Tee(path, sys.__stderr__)


def size_of(path):
    """File size for messages: bytes, KB or MB, whichever reads naturally."""
    n = os.path.getsize(path)
    if n < 1000:
        return f"{n} bytes"
    return f"{n / 1e3:.0f} KB" if n < 1e6 else f"{n / 1e6:.1f} MB"


def stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def modules():
    import common as C
    import exp_a
    import exp_n1
    import exp_n3
    import exp_t
    import param_session
    import pub_order as PO
    import shot_time
    return C, {"A": exp_a, "N1": exp_n1, "N3": exp_n3, "T": exp_t, "S1": shot_time, "S2": param_session}, PO


def build_exp(C, mod, name, extra, backend, bname, topology=None):
    """Jobs and manifest for one experiment on `backend` (live calibration, or the offline model of `bname`)."""
    p = argparse.ArgumentParser()
    mod.add_args(p)
    a = p.parse_args(extra)
    machine = C.machine_of(bname)
    a.shots, a.reps, a.seed, a.pub_order = mod.SHOTS, mod.REPS, 11, "listed"
    a.exp, a.backend, a.machine = name, bname, machine
    placer = C.Placer(backend, seed=a.seed)
    dead, off = C.defects(backend.target, topology)
    jobs, info = mod.build(placer, a, dead, off)
    est = C.cost_model(placer, machine, a.shots)
    tot_span = tot_billed = 0
    for j in jobs:
        span, billed = est(j)
        j["est_span_s"], j["est_billed_s"] = round(span, 3), billed
        tot_span += span
        tot_billed += billed
    manifest = {"experiment": name, "backend": bname, "backend_model": backend.name, "machine": machine,
                "mode": "submit", "args": extra, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "shots": a.shots, "reps": a.reps, "dead_qubits": sorted(dead), "disabled_couplers": sorted(off),
                "est_total_span_s": round(tot_span, 1), "est_total_billed_s": tot_billed, **info}
    print(f"  {name} {' '.join(extra)}: {len(jobs)} jobs, {sum(len(j['pubs']) for j in jobs)} circuits, "
          f"{a.shots} shots each, estimated {tot_billed} s billed")
    print(f"      regions: {', '.join(sorted(info.get('regions', {})))}")
    import sched_check as SC
    pinned = SC.selfcheck(placer, jobs)   # construction check before submitting; says nothing about results
    if pinned["asap"][1]:
        manifest["timing_selfcheck"] = {k: {"ok": v[0], "total": v[1]} for k, v in pinned.items()}
        if any(v[0] != v[1] for v in pinned.values()):
            raise SystemExit(f"{name}: circuit construction check failed")
    return {"name": name, "jobs": jobs, "manifest": manifest, "shots": a.shots, "est": tot_billed}


def build_run(C, M, PO, run, backend, topology=None):
    """Build every item of a run on its machine. Returns (items, total estimate, total limit)."""
    items, total, cap = [], 0, 0
    bname = backend_of(run)
    for name, extra, limit in RUNS[run]["items"]:
        if name == "ORDER":
            dead, _ = C.defects(backend.target, topology)
            circs, info = PO.build(backend.target, dead)
            for c in circs:
                for inst in c.data:
                    qs = tuple(c.find_bit(q).index for q in inst.qubits)
                    if inst.operation.name != "barrier" and not backend.target.instruction_supported(inst.operation.name, qs):
                        raise SystemExit(f"order job: {inst.operation.name} on {qs} not supported")
            print(f"  ORDER: 1 job, {len(circs)} circuits, 1000 shots, estimated 3 s billed")
            items.append({"name": "ORDER", "dead": sorted(dead), "est": 3})
        elif name in SPECIAL:
            items.append(M[name].build(backend, topology))
        else:
            items.append(build_exp(C, M[name], name, extra, backend, bname, topology))
        total += items[-1]["est"]
        cap += limit
    return items, total, cap


def snapshot(backend, path):
    """Calibration and configuration at this moment."""
    out = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "backend": backend.name}
    try:
        out["properties"] = backend.properties(refresh=True).to_dict()
    except Exception as e:  # noqa: BLE001
        out["properties_error"] = repr(e)
    try:
        conf = backend.configuration()
        out["configuration"] = {k: getattr(conf, k, None) for k in (
            "backend_version", "processor_type", "dt", "rep_delay_range", "default_rep_delay", "n_qubits")}
    except Exception as e:  # noqa: BLE001
        out["configuration_error"] = repr(e)
    with open(path, "w") as f:
        json.dump(out, f, indent=1, default=str)


def offline(C, run):
    """The offline model of a run's machine and its topology file (None for Heron: FakeFez has its own)."""
    bname = backend_of(run)
    machine = C.machine_of(bname)
    return C.sim_backend(machine, bname), (C.topology_file(bname) if machine == "nighthawk" else None)


def environment(bname=None):
    import numpy
    import qiskit
    import qiskit_ibm_runtime
    return {"python": platform.python_version(), "os": platform.platform(), "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__, "numpy": numpy.__version__, "backend": bname or BACKEND}


def connect(C, env, bname=None, cache={}):
    """(service, backend) for `bname` (default BACKEND), connecting once per machine."""
    bname = bname or BACKEND
    if bname in cache:
        return cache[bname]
    if not os.path.exists(env):
        sys.exit(f"no credentials file {env}: copy ibm.env.example to ibm.env and paste in your API key and CRN")
    if "paste-" in open(env).read():
        sys.exit(f"{env} still holds the example values: paste in your own API key and instance CRN")
    print(f"connecting to IBM ({bname}) ...", flush=True)
    try:
        service, backend = C.real_backend(bname, env)
    except Exception as e:  # noqa: BLE001 - wrong key, wrong CRN, or no access to the machine
        sys.exit(f"could not reach {bname} with the credentials in {env}: {e}\n"
                 f"Check the API key and CRN, and that the instance has access to {bname}.")
    st = backend.status()
    print(f"  {backend.name}: operational={st.operational}, status={st.status_msg}, pending jobs={st.pending_jobs}")
    cache[bname] = (service, backend)
    return service, backend


def run_dirs(run=None):
    return sorted(d for r in ([run] if run else RUNS) for d in glob.glob(os.path.join(RESULTS, r + "_*"))
                  if os.path.isdir(d))


def exp_dirs(run_dir):
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(run_dir, "*", "manifest.json")))


def submitted(run):
    """{experiment: newest run folder} for the experiments of `run` that have at least one job at IBM."""
    out = {}
    for d in run_dirs(run):
        for e in exp_dirs(d):
            m = json.load(open(os.path.join(e, "manifest.json")))
            if m.get("job_id") or any(j.get("job_id") for j in m.get("jobs", [])):
                out[os.path.basename(e)] = d
    return out


def not_submitted(run_dir):
    """Rename a run folder that never reached IBM so it is not mistaken for a run."""
    dst = os.path.join(RESULTS, "not_submitted_" + os.path.basename(run_dir))
    os.rename(run_dir, dst)
    return dst


# ---------------------------------------------------------------- commands

def cmd_selftest(a):
    log_to(os.path.join(RESULTS, "logs", f"selftest_{stamp()}.log"))
    print("environment:", environment())
    C, M, PO = modules()
    ok = PO.selftest()
    out = os.path.join(RESULTS, "selftest")
    for run in RUNS:
        backend, topo = offline(C, run)
        print(f"building {run} on the offline {backend_of(run)} model:")
        items, total, cap = build_run(C, M, PO, run, backend, topology=topo)
        print(f"  {run} estimate: {total} s billed (limit {cap} s)")
        ok &= total <= cap
        for it in items:
            if it["name"] == "ORDER":
                continue
            d = os.path.join(out, f"{run}_{it['name']}")
            if it["name"] in SPECIAL:
                M[it["name"]].simulate(it, d, backend, backend_of(run))
                ok &= os.path.exists(os.path.join(d, "jobs.csv"))
                continue
            C.save_manifest(d, it["manifest"], it["jobs"])
            C.run_sim(it["jobs"][:1], backend.target, 500, 11, 0.0, "listed", d, it["manifest"])
            _, res = C.load(d)
            ok &= sum(sum(c.values()) for c in res[it["jobs"][0]["name"]]["pubs"][0].values()) > 0
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def cmd_sim(a):
    """Rehearse a run on the local simulator: same jobs, same file layout, a deliverable named <file>-SIM.
    Circuits are built on the offline model of the machine (real layout and defects, generic error rates).
    The simulator has no crosstalk and no memory between circuits, so the data only exercises the pipeline."""
    import numpy as np
    C, M, PO = modules()
    for run in (list(RUNS) if a.run == "all" else [a.run]):
        backend, topo = offline(C, run)
        placer = C.Placer(backend)
        run_dir = os.path.join(RESULTS, f"sim_{run}_{stamp()}")
        os.makedirs(run_dir)
        print(f"simulating {run} on the offline {backend_of(run)} model:")
        items, total, _ = build_run(C, M, PO, run, backend, topology=topo)
        with open(os.path.join(run_dir, "environment.json"), "w") as f:
            json.dump({**environment(backend_of(run)), "simulated": True}, f, indent=1)
        for it in items:
            if it["name"] == "ORDER":
                # per-shot bits for a circuit order like the ones seen on fez: listed, with neighbours swapped
                d = os.path.join(run_dir, "pub_order")
                os.makedirs(d)
                circs, info = PO.build(backend.target, set(it["dead"]))
                rng = np.random.default_rng(11)
                order = list(range(info["n_pubs"]))
                for i in range(len(order) - 1):
                    if rng.random() < 0.3:
                        order[i], order[i + 1] = order[i + 1], order[i]
                bits = PO.simulate(order, shots=1000, n=info["n_pubs"], groups=info["groups"])
                with open(os.path.join(d, "manifest.json"), "w") as f:
                    json.dump({"experiment": "pub_order", "backend": backend_of(run), "job_id": "simulated", "shots": 1000,
                               "simulated": True, **info}, f, indent=1)
                with open(os.path.join(d, "results.json"), "w") as f:
                    json.dump({"bitstrings": [["".join(str(x) for x in row[::-1]) for row in b] for b in bits],
                               "span_order": order, "simulated": True}, f)
                print("  simulated the order job")
                continue
            d = os.path.join(run_dir, it["name"])
            if it["name"] in SPECIAL:
                M[it["name"]].simulate(it, d, backend, backend_of(run))
                print(f"  simulated {it['name']}")
                continue
            manifest = {**it["manifest"], "mode": "sim", "simulated": True}
            C.save_manifest(d, manifest, it["jobs"])
            C.run_sim(it["jobs"], backend.target, it["shots"], 11, 0.0, "shuffle", d, manifest)
            if it["name"] == "T":   # IBM returns each circuit's schedule; write ours in the same table format
                os.makedirs(os.path.join(d, "schedules"))
                for j in it["jobs"]:
                    for i, (circ, _) in enumerate(j["pubs"]):
                        with open(os.path.join(d, "schedules", f"{j['name']}_pub{i}.txt"), "w") as f:
                            for name, qs, start, dur in placer.timeline(circ, "alap"):
                                for q in qs:
                                    f.write(f"main,{name}_{'_'.join(map(str, qs))},Qubit {q},"
                                            f"{placer.to_dt(start)},{placer.to_dt(dur)},play\n")
        out = os.path.join(HERE, RUNS[run]["file"] + "-SIM.tar.gz")
        with tarfile.open(out, "w:gz") as tar:
            tar.add(run_dir, arcname=os.path.join(RUNS[run]["file"] + "-SIM", os.path.basename(run_dir)))
        print(f"SIMULATED DELIVERABLE: {os.path.basename(out)} ({size_of(out)}). "
              f"A real run of {run} would bill about {total} s.\n")
    return 0


def cmd_check(a):
    log_to(os.path.join(RESULTS, "logs", f"check_{stamp()}.log"))
    print("environment:", environment())
    C, M, PO = modules()
    ok = True
    for run in RUNS:
        service, backend = connect(C, a.env, backend_of(run))
        print(f"building {run} on today's calibration ({backend_of(run)}):")
        try:
            _, total, cap = build_run(C, M, PO, run, backend)
        except SystemExit as e:
            print(f"  cannot build {run}: {e}")
            ok = False
            continue
        ok &= total <= cap
        print(f"  {run} estimate: {total} s billed (limit {cap} s) {'OK' if total <= cap else 'TOO HIGH'}")
    print("\nCHECK", "PASSED: ready to run" if ok else "FAILED: do not run; send us results/logs/")
    return 0 if ok else 1


def cmd_run(a):
    run, spec = a.run, RUNS[a.run]
    if submitted(run) and not a.again:
        sys.exit(f"{run} was already submitted. Use 'python nighthawk.py resume' to finish its download. "
                 f"Only repeat a run with --again if we asked you to.")
    need = spec.get("needs")
    if need and not os.path.exists(deliverable(need)):
        sys.exit(f"run '{need}' first: {os.path.basename(deliverable(need))} does not exist yet. Send it to us and "
                 f"wait for our confirmation before running {run}.")
    if spec.get("after"):
        first, min_hours = spec["after"]
        d1 = sorted(submitted(first).values())
        if not d1:
            sys.exit(f"{run} repeats part of '{first}': run that first")
        hours = (time.time() - os.path.getmtime(os.path.join(d1[-1], "submitted.json"))) / 3600
        if hours < min_hours and not a.again:
            sys.exit(f"'{first}' was submitted {hours:.1f} h ago; wait until it is at least {min_hours} h "
                     f"(the point of {run} is a different calibration)")

    run_dir = os.path.join(RESULTS, f"{run}_{stamp()}")
    os.makedirs(run_dir)
    log_to(os.path.join(run_dir, "log.txt"))
    C, M, PO = modules()
    service, backend = connect(C, a.env, backend_of(run))
    with open(os.path.join(run_dir, "environment.json"), "w") as f:
        json.dump(environment(backend_of(run)), f, indent=1)
    snapshot(backend, os.path.join(run_dir, "calibration_at_submit.json"))
    print(f"building {run} on today's calibration:")
    items, total, cap = build_run(C, M, PO, run, backend)
    if total > cap:
        print(f"STOP: estimate {total} s is above the {cap} s limit. Nothing was submitted.")
        not_submitted(run_dir)
        sys.exit("run 'python nighthawk.py pack' and send us nighthawk_all.tar.gz")
    print(f"\n{run}: estimated {total} s (~{total / 60:.1f} min) of QPU time billed to the account.")
    if need:
        print(f"Only continue if we have confirmed your {RUNS[need]['file']} results.")
    if any(it["name"] == "S2" for it in items):
        print("S2 runs one IBM session: it is billed for the session's wall-clock time, and the script must stay "
              "running until it has submitted its last job (a few minutes once the session starts).")
    if not a.yes and input("Type yes to submit: ").strip().lower() != "yes":
        not_submitted(run_dir)
        sys.exit("not submitted")

    with open(os.path.join(run_dir, "submitted.json"), "w") as f:
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "estimate_billed_s": total}, f)
    for it in items:
        if it["name"] == "ORDER":
            PO.submit(backend, os.path.join(run_dir, "pub_order"), dead=it["dead"])
        elif it["name"] == "S1":
            M["S1"].submit(backend, os.path.join(run_dir, "S1"), it, backend_of(run))
        elif it["name"] == "S2":
            try:
                M["S2"].submit(backend, os.path.join(run_dir, "S2"), it, backend_of(run))
            except M["S2"].NoSession as e:
                if not submitted(run):
                    not_submitted(run_dir)
                sys.exit(str(e))
        else:
            d = os.path.join(run_dir, it["name"])
            C.save_manifest(d, it["manifest"], it["jobs"])
            C.submit(it["jobs"], backend, it["shots"], d, it["manifest"])
    print("\nall jobs submitted; waiting for results (safe to stop with Ctrl-C and run 'resume' later)\n")
    download(C, PO, service, backend, run_dir)
    return 0


def run_of(run_dir):
    return os.path.basename(run_dir).rsplit("_", 1)[0]


def write_deliverable(run):
    """<file>.tar.gz with every folder of this run: jobs, job IDs, raw results, calibration and logs."""
    out = deliverable(run)
    with tarfile.open(out, "w:gz") as tar:
        for d in run_dirs(run):
            tar.add(d, arcname=os.path.join(RUNS[run]["file"], os.path.basename(d)))
    return out


def download(C, PO, service, backend, run_dir):
    """Download raw results only; nothing is analyzed on this side."""
    for d in exp_dirs(run_dir):
        if os.path.basename(d) == "pub_order":
            PO.fetch(service, d, analyze_now=False)
        elif os.path.basename(d) == "S1":
            import shot_time
            shot_time.fetch(service, d)
        elif os.path.basename(d) == "S2":
            import param_session
            param_session.fetch(service, d)
        else:
            C.fetch(service, d)
    snapshot(backend, os.path.join(run_dir, f"calibration_at_fetch_{stamp()}.json"))
    if not summarize(run_dir):
        print("\nsome jobs are missing or failed, so the deliverable was not written. Run "
              "'python nighthawk.py resume' later; if 'status' still shows failures, run 'pack' and send that.")
        return
    out = write_deliverable(run_of(run_dir))
    print(f"\nall results downloaded.\nDELIVERABLE: {os.path.basename(out)} "
          f"({size_of(out)}) in {HERE}. Send us this file.")


def cmd_resume(a):
    log_to(os.path.join(RESULTS, "logs", f"resume_{stamp()}.log"))
    C, M, PO = modules()
    for run_dir in run_dirs():
        if not summarize(run_dir, quiet=True):
            service, backend = connect(C, a.env, backend_of(run_of(run_dir)))
            print(f"\n{os.path.basename(run_dir)}:")
            with open(os.path.join(run_dir, "log.txt"), "a") as f:
                f.write(f"\n--- resume {stamp()} ---\n")
            download(C, PO, service, backend, run_dir)
    if all(summarize(d, quiet=True) for d in run_dirs()):
        print("\nnothing left to download")
    for run in RUNS:   # a complete run whose deliverable is missing (for example deleted) gets it again
        if submitted(run) and all(summarize(d, quiet=True) for d in run_dirs(run)) and not os.path.exists(deliverable(run)):
            print(f"DELIVERABLE: {os.path.basename(write_deliverable(run))}")
    return 0


def summarize(run_dir, quiet=False):
    """Print one line per experiment; True when every job was submitted and has results."""
    complete = True
    for d in exp_dirs(run_dir):
        m = json.load(open(os.path.join(d, "manifest.json")))
        r = json.load(open(os.path.join(d, "results.json"))) if os.path.exists(os.path.join(d, "results.json")) else {}
        errs = json.load(open(os.path.join(d, "errors.json"))) if os.path.exists(os.path.join(d, "errors.json")) else {}
        if m.get("experiment") == "pub_order":
            n, sub, got = 1, 1, int(bool(r))
            billed = (r.get("usage") or {}).get("quantum_seconds", 0) if r else 0
        else:
            n = len(m["jobs"])
            sub = sum(1 for j in m["jobs"] if j.get("job_id"))
            got = sum(1 for j in m["jobs"] if j["name"] in r)
            billed = sum(((r[k].get("usage") or {}).get("quantum_seconds") or 0) for k in r)
            if m.get("experiment") == "S2":   # its session is billed as a whole
                import param_session
                billed = param_session.billed_s(d)
        complete &= (sub == n and got == n)
        if not quiet:
            print(f"  {os.path.basename(run_dir)}/{os.path.basename(d):<10} jobs {n:>3}  submitted {sub:>3}  "
                  f"downloaded {got:>3}  failed {len(errs):>2}  billed {billed} s")
    return complete


def cmd_status(a):
    if not run_dirs():
        print("no runs yet")
    for d in run_dirs():
        summarize(d)
    return 0


def cmd_pack(a):
    if not os.path.isdir(RESULTS):
        sys.exit("no results/ yet")
    incomplete = [os.path.basename(d) for d in run_dirs() if not summarize(d, quiet=True)]
    if incomplete:
        print(f"note: {', '.join(incomplete)} is not complete (see 'status'); packing what is there")
    out = os.path.join(HERE, "nighthawk_all.tar.gz")
    with tarfile.open(out, "w:gz") as tar:
        tar.add(RESULTS, arcname="results", filter=lambda ti: None if "/selftest" in ti.name else ti)
    print(f"wrote {out} ({size_of(out)}). Send this file back.")
    return 0


def main():
    global BACKEND
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default=os.path.join(HERE, "ibm.env"), help="credentials file (default ibm.env)")
    p.add_argument("--backend", default=BACKEND, choices=["ibm_phoenix", "ibm_chicago"],
                   help="only if we ask you to: the other Nighthawk machine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("check")
    r = sub.add_parser("run")
    r.add_argument("run", choices=list(RUNS))
    r.add_argument("--yes", action="store_true", help="do not ask before submitting")
    r.add_argument("--again", action="store_true", help="only if we ask you to: allow a repeat or an early n3-repeat")
    sm = sub.add_parser("sim")
    sm.add_argument("run", choices=list(RUNS) + ["all"])
    sub.add_parser("resume")
    sub.add_parser("status")
    sub.add_parser("pack")
    a = p.parse_args()
    BACKEND = a.backend
    return {"selftest": cmd_selftest, "check": cmd_check, "run": cmd_run, "sim": cmd_sim, "resume": cmd_resume,
            "status": cmd_status, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
