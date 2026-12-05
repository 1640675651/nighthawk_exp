"""Experiment N3: crosstalk between directly coupled 2x2 cells on Nighthawk
(Real-Hardware Experiments/N3-coupled-cell-crosstalk.md). N2's Nighthawk conditions ride along (--no-n2 to drop).

One job per victim cell and repetition, holding every victim's conditions as PUBs (--no-pack: one job
per victim). Nighthawk time is charged mostly per job (about 3 s minimum each, against 0.1 s for 4,000
shots of one circuit), so packing the four victims into one job halves the cost for the same circuits.
N3 does not depend on the order of PUBs, and each victim's baseline stays in its own job.
spatial.Frame lays every PUB out in a gate phase and a readout phase so the aggressor's timing is fixed.
"""
import common as C
import spatial as SP

MACHINE = "nighthawk"
DEFAULT_BACKEND = "ibm_phoenix"   # ibm_chicago is the other Nighthawk
SHOTS, REPS = 4000, 5
VICTIMS = ["probe", "cat_state_n4", "adder_n4", "ramsey"]
N2_VICTIMS = ["cat_state_n4", "ramsey"]
LABELS = {"n3_1": "N3-1 neighbour, 1 link, delay", "n3_2": "N3-2 neighbour, 1 link, stress",
          "n3_3": "N3-3 neighbour, 1 link, real", "n3_4": "N3-4 shifted, 2 links, stress",
          "n3_5": "N3-5 far, stress", "n3_6": "N3-6 four neighbours, stress",
          "reset1": "N2 reset in gates, 1 link", "reset2": "N2 reset in gates, 2 links",
          "resetfar": "N2 reset in gates, far", "reset1_ro": "N2 reset in readout, 1 link",
          "reset2_ro": "N2 reset in readout, 2 links", "resetfar_ro": "N2 reset in readout, far"}


def add_args(p):
    p.add_argument("--victims", nargs="+", default=VICTIMS)
    p.add_argument("--victim-cells", type=int, default=2, help="how many victim cells (best-scoring first)")
    p.add_argument("--victim-cell", type=int, nargs=2, default=None, metavar=("I", "J"),
                   help="force one victim cell (2x2 grid index)")
    p.add_argument("--conditions", nargs="+", default=None, help="subset, e.g. n3_2 n3_6 for the second day")
    p.add_argument("--no-n2", action="store_true")
    p.add_argument("--no-pack", action="store_true", help="one job per victim instead of one per victim cell")
    p.add_argument("--ramsey-t", type=float, default=10e-6)


def build(placer, a, dead, off):
    default, _ = C.rep_delays(placer.backend, MACHINE)
    sites = SP.nh_victim_cells(placer, dead, off, k=1 if a.victim_cell else a.victim_cells, override=a.victim_cell)
    jobs, ideals = [], {}
    for s in sites:
        V, nb, sh, far = s["victim"], s["neighbours"], s["shifted"], s["far"]
        per_victim = []
        for victim in a.victims:
            vloc = SP.victim_local(placer, victim, V, a.ramsey_t)
            ideals[victim] = SP.victim_ideal(victim, len(V["phys"]))
            real = placer.local("cat_state_n4" if victim == "adder_n4" else "adder_n4", nb["side"])
            fr = SP.Frame(placer, victim, vloc, V)
            fr.add("n3_1", ("idle_meas", nb["side"]))
            fr.add("n3_2", ("stress", nb["side"]), inject=True)
            fr.add("n3_3", ("real", nb["side"], real))
            fr.add("n3_4", ("stress", sh))
            fr.add("n3_5", ("stress", far))
            fr.add("n3_6", *[("stress", nb[d]) for d in ("right", "up", "down", "left")], inject=True)
            if not a.no_n2 and victim in N2_VICTIMS:
                SP.add_resets(fr, {"reset1": nb["side"], "reset2": sh, "resetfar": far})
            fr.finish()   # the gate-phase length comes from all conditions, also when only a subset runs
            conds = [c for c in fr.conds if c != "none" and (not a.conditions or c in a.conditions)]
            per_victim.append((victim, fr, conds))
        pubs_of = lambda fr, conds: [fr.pub("none"), fr.pub("none")] + [fr.pub(c) for c in conds]
        meta_of = lambda group: {"stress_layers": {v: max(fr.L.values()) for v, fr, _ in group},
                                 "gate_phase_dt": {v: fr.S for v, fr, _ in group}}
        for r in range(a.reps):
            if getattr(a, "no_pack", False):
                for victim, fr, conds in per_victim:
                    jobs.append(C.job(f"{V['name']}_{victim}_r{r}", pubs_of(fr, conds), default,
                                      **meta_of([(victim, fr, conds)])))
            else:
                pubs = [p for _, fr, conds in per_victim for p in pubs_of(fr, conds)]
                jobs.append(C.job(f"{V['name']}_r{r}", pubs, default, **meta_of(per_victim)))
    info = {"regions": {s["victim"]["name"]: {"victim": s["victim"], "neighbours": s["neighbours"],
                                              "shifted": s["shifted"], "far": s["far"],
                                              "distances": s["distances"]} for s in sites},
            "ideals": ideals, "default_rep_delay": default}
    return jobs, info


def analyze(m, results, a, rng):
    rows = SP.analyze(m, results, rng)
    SP.print_rows(rows, LABELS)
    pm = SP.position_matched(m, results)
    SP.print_position_matched(pm, LABELS)
    eff = {r["condition"]: r["effect"] for r in rows}
    by = lambda c: [r for r in rows if r["condition"] == c]
    one_link = any(r["effect"] for c in ("n3_2", "n3_6") for r in by(c))   # N2's reset rows do not decide padding
    two_link = any(r["effect"] for r in by("n3_4"))
    if not one_link:
        decision = "no padding: 1-link stress is within the noise floor"
    elif not two_link:
        decision = "padding needed: 1-link stress shows an effect, 2 links does not"
    else:
        decision = "isolation open: even 2 links shows an effect"
    print("\npartition decision:", decision)
    return {"rows": rows, "decision": decision, "effects": eff, "position_matched": pm}
