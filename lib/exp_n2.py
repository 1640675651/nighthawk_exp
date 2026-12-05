"""Experiment N2: reset disturbance across regions (Real-Hardware Experiments/N2-reset-disturbance.md).

Heron (default): victims ghz7, qaoa_n6, ramsey in cell (1,1); reset of the right neighbour cell
(2 links, the distance between quOS cells there) and of a far line. The 1-link padding line
(48, 49, 50 for cell (1,1)) is a layout quOS never produces on Heron; --one-link adds it back.
Nighthawk (--backend ibm_chicago): victims cat_state_n4 (GHZ-4) and ramsey in the N3 victim cell;
normally run inside N3's jobs, this standalone mode is for checking.
One job per repetition holds every victim x condition, with 'none' twice per victim. Each reset is
run twice: during the victim's gates and during its readout (spatial.Frame fixes the timing).
"""
import math

import common as C
import spatial as SP

MACHINE = None   # both; decided by --backend
DEFAULT_BACKEND = "ibm_fez"
SHOTS, REPS = 4000, 5
LABELS = {"reset1": "reset in gates, 1 link", "reset2": "reset in gates, 2 links", "resetfar": "reset in gates, far",
          "reset1_ro": "reset in readout, 1 link", "reset2_ro": "reset in readout, 2 links",
          "resetfar_ro": "reset in readout, far"}


def add_args(p):
    p.add_argument("--victim-cell", type=int, nargs=2, default=None, metavar=("I", "J"))
    p.add_argument("--victims", nargs="+", default=None)
    p.add_argument("--ramsey-t", type=float, default=10e-6)
    p.add_argument("--one-link", action="store_true", help="Heron: also reset the 1-link padding line")


def heron_sites(placer, dead, off, cell):
    from vm_constants_heronr2_Cshape import hc_backend
    t = placer.target
    cells = C.heron_cells(t, dead, off)
    i, j = cell
    V, right = cells[(i, j)], cells.get((i, j + 1))
    if right is None or j >= len(hc_backend[i]):
        raise SystemExit(f"cell {cell} has no right neighbour")
    pad = hc_backend[i][j][0]
    line1 = C.make_region("line1", [pad, right["phys"][0], right["phys"][1]], [(0, 1), (1, 2)], t, dead, off)
    adj = C.coupling_graph(t)
    far_cell = max((c for c in cells.values() if c["usable"]), key=lambda c: C.distance(adj, V["phys"], c["phys"]))
    far = C.make_region("far_line", far_cell["phys"][:3], [(0, 1), (1, 2)], t, dead, off)
    for r in (V, right, line1, far):
        if not r["usable"]:
            raise SystemExit(f"{r['name']} is not usable today (dead qubit or disabled coupler)")
    dist = SP.check_distances(adj, V, {"reset1": (line1, 1, 1), "reset2": (right, 2, 2),
                                       "resetfar": (far, 5, math.inf)})
    return V, {"reset1": line1, "reset2": right, "resetfar": far}, dist


def build(placer, a, dead, off):
    machine = "heron" if placer.target.num_qubits == 156 else "nighthawk"
    default, _ = C.rep_delays(placer.backend, machine)
    if machine == "heron":
        V, regions, dist = heron_sites(placer, dead, off, tuple(a.victim_cell or (1, 1)))
        victims = a.victims or ["ghz7", "qaoa_n6", "ramsey"]
        if not getattr(a, "one_link", False):
            regions = {k: r for k, r in regions.items() if k != "reset1"}
            dist = {k: d for k, d in dist.items() if k != "reset1"}
    else:
        s = SP.nh_victim_cells(placer, dead, off, k=1, override=a.victim_cell)[0]
        V = s["victim"]
        regions = {"reset1": s["neighbours"]["side"], "reset2": s["shifted"], "resetfar": s["far"]}
        dist = {k: s["distances"][n] for k, n in (("reset1", "side"), ("reset2", "shifted"), ("resetfar", "far"))}
        victims = a.victims or ["cat_state_n4", "ramsey"]
    ideals, frames = {}, []
    for victim in victims:
        vloc = SP.victim_local(placer, victim, V, a.ramsey_t)
        ideals[victim] = SP.victim_ideal(victim, len(V["phys"]))
        fr = SP.Frame(placer, victim, vloc, V)
        SP.add_resets(fr, regions)
        if "reset1" not in regions:           # sim --inject needs a target: the nearest reset that runs
            fr.conds["reset2"]["inject"] = True
        frames.append(fr.finish())
    jobs = []
    for r in range(a.reps):
        pubs = []
        for fr in frames:
            pubs += [fr.pub("none"), fr.pub("none")] + [fr.pub(c) for c in fr.conds if c != "none"]
        jobs.append(C.job(f"n2_r{r}", pubs, default))
    info = {"regions": {"victim": V, **regions}, "distances": dist, "ideals": ideals, "default_rep_delay": default}
    return jobs, info


def analyze(m, results, a, rng):
    rows = SP.analyze(m, results, rng)
    SP.print_rows(rows, LABELS)
    pm = SP.position_matched(m, results)
    SP.print_position_matched(pm, LABELS)
    by = lambda c: any(r["effect"] for r in rows if r["condition"] in (c, c + "_ro"))   # gates or readout
    ran = {r["condition"] for r in rows}
    v = {name: by(c) for name, c in (("reset_1link", "reset1"), ("reset_2links", "reset2"), ("reset_far", "resetfar"))
         if c in ran or c + "_ro" in ran}
    print("\nverdict:", v, "->",
          "synchronous scheduling argument stands (disturbance at 2 links)" if v.get("reset_2links") else
          "no disturbance at 2 links: drop reset crosstalk as a reason for synchronous scheduling")
    return {"rows": rows, "verdict": v, "position_matched": pm}
