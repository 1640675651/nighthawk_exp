"""Experiment A: time interleaving on Heron (Real-Hardware Experiments/A-time-interleaving.md).

Jobs
  main     one per victim and repetition: [V, hhl_n7, V, xall, V, meas, V, V] on the best, median
           and worst cells in parallel (reset on, default rep_delay)
  sweep    per rep_delay and repetition: [probe, xall, probe, probe, cat, xall, cat, cat]
  control  one job: [probe, xall, probe, probe] with init_qubits=False and the minimum rep_delay
"""
import common as C
import interleave as IL

MACHINE = "heron"
DEFAULT_BACKEND = "ibm_fez"
SHOTS, REPS = 4000, 3
VICTIMS = ["probe", "wstate_n3", "cat_state_n4", "adder_n4", "qaoa_n6", "simon_n6"]
AGGRESSORS = ["hhl_n7", "xall", "meas"]   # B4, B3, B2 in the writeup; B1 is the victim itself


def add_args(p):
    p.add_argument("--victims", nargs="+", default=VICTIMS)
    p.add_argument("--n-cells", type=int, default=3, choices=[1, 2, 3], help="best / worst / median cells in parallel")
    p.add_argument("--sweep-delays", nargs="+", type=float, default=[100e-6, 50e-6],
                   help="extra rep_delays (s) for the sweep, besides the default and the minimum")
    p.add_argument("--no-sweep", action="store_true")
    p.add_argument("--no-control", action="store_true")


def build(placer, a, dead, off):
    cells = C.heron_cells(placer.target, dead, off)
    chosen = C.pick_spread(cells, a.n_cells, C.grid_adjacent) if a.n_cells > 1 else \
        [min((k for k in cells if cells[k]["usable"]), key=lambda k: cells[k]["score"])]
    regions = [cells[k] for k in chosen]
    default, minimum = C.rep_delays(placer.backend, MACHINE)
    jobs = []
    for v in a.victims:
        for r in range(a.reps):
            jobs.append(IL.cyclic_job(placer, f"main_{v}_r{r}", v, AGGRESSORS, regions, default))
    sweep_v = [v for v in ("probe", "cat_state_n4") if v in a.victims]
    if not a.no_sweep and sweep_v:
        delays = sorted({default, minimum, *a.sweep_delays}, reverse=True)
        for rd in delays:
            for r in range(a.reps):
                jobs.append(IL.paired_job(placer, f"sweep_{rd * 1e6:g}us_r{r}", sweep_v, "xall",
                                          {v: regions for v in sweep_v}, rd))
    if not a.no_control and "probe" in a.victims:
        jobs.append(IL.paired_job(placer, "control", ["probe"], "xall", {"probe": regions}, minimum,
                                  init_qubits=False, kind="control"))
    n_bits = {v: (7 if v == "probe" else C.qasmbench(v).num_clbits) for v in a.victims}
    info = {"regions": {r["name"]: r for r in regions}, "ideals": IL.ideals_for(a.victims, n_bits),
            "default_rep_delay": default, "min_rep_delay": minimum}
    return jobs, info


def analyze(m, results, a, rng):
    rows = IL.analyze(m, results, a.pub_order, rng)
    IL.print_rows(rows)
    IL.print_coverage(IL.coverage(m, results, a.pub_order), results)
    v = IL.verdict(rows, m["default_rep_delay"] * 1e6)
    print("\nverdict:", v)
    if v["run_E"]:
        print("-> E is triggered (effect at the default rep_delay, or the positive control failed).")
    elif v["claim_holds"]:
        print("-> claim holds; E goes back to the reserve. Rewrite 5_eval.tex:724 to cite A.")
    return {"rows": rows, "verdict": v}
