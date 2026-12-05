"""Time-interleaving experiments (A on Heron, N1 on Nighthawk): shared build and analysis.

A job is a cyclic list of PUBs on the same regions. In every shot each PUB runs once, so PUB j is
always preceded by the same PUB, and the condition of a victim PUB is the program of its predecessor.

    layout [A, B4, A, B3, A, B2, A, A]
    listed or reversed order: A<-B4, A<-B3, A<-B2, A<-A (baseline), and one more A<-A, the
    duplicate baseline for the noise floor.

IBM does not keep to one order: it is mostly the listed one with neighbours swapped here and there,
different in every job (common.exec_order). The analysis therefore labels each victim PUB from the
order its own job reports, and falls back to --pub-order only for results without one. A swap can
leave an aggressor with no victim after it in that job; coverage() counts how often that happened.
"""
import common as C


def build_pub(placer, prog, regions, victim):
    """One PUB running `prog` on every region in parallel, one register per region."""
    local = placer.local(prog, regions[0])
    regs = [f"v{i}" for i in range(len(regions))]
    circ = placer.pub([(local, r, reg) for r, reg in zip(regions, regs)], name=prog)
    meta = {"program": prog, "regs": regs, "victim_pub": victim,
            "victim_regs": regs if victim else [], "cells": [r["name"] for r in regions]}
    return circ, meta


def cyclic_job(placer, name, victim, aggressors, regions, rep_delay, init_qubits=True, **meta):
    """[V, agg1, V, agg2, ..., V, V]: every aggressor once before V, plus two V-after-V baselines."""
    pubs = []
    for agg in aggressors:
        pubs.append(build_pub(placer, victim, regions, True))
        pubs.append(build_pub(placer, agg, regions, False))
    pubs.append(build_pub(placer, victim, regions, True))
    pubs.append(build_pub(placer, victim, regions, True))
    return C.job(name, pubs, rep_delay, init_qubits, kind="main", **meta)


def paired_job(placer, name, victims, aggressor, regions_of, rep_delay, init_qubits=True, kind="sweep"):
    """[V1, agg, V1, V1, V2, agg, V2, V2, ...]: each victim once after the aggressor and once after itself."""
    pubs = []
    for v in victims:
        regions = regions_of[v]
        pubs += [build_pub(placer, v, regions, True), build_pub(placer, aggressor, regions, False),
                 build_pub(placer, v, regions, True), build_pub(placer, v, regions, True)]
    return C.job(name, pubs, rep_delay, init_qubits, kind=kind)


def ideals_for(victims, n_bits):
    out = {}
    for v in victims:
        if v == "probe":
            out[v] = {"0" * n_bits[v]: 1.0}
        else:
            out[v] = C.ideal_dist(C.qasmbench(v))
    return out


# ---------------------------------------------------------------- analysis

def analyze(m, results, order, rng):
    """Rows of Δ = d(victim after X) - d(victim after itself), per victim, region, rep_delay, init."""
    per_job = {}
    for j in m["jobs"]:
        res = results.get(j["name"])
        if not res:
            continue
        pubs, n = j["pubs"], len(j["pubs"])
        job_order = res.get("exec_order") or order
        for k, meta in enumerate(pubs):
            if not meta.get("victim_pub"):
                continue
            prev = pubs[C.predecessor(k, n, job_order)]["program"]
            cond = "self" if prev == meta["program"] else prev
            for reg, cell in zip(meta["victim_regs"], meta["cells"]):
                key = (meta["program"], cell, j["rep_delay"], j["init_qubits"], j["meta"].get("kind", "main"))
                per_job.setdefault(key, {}).setdefault(j["name"], {}).setdefault(cond, []).append(
                    res["pubs"][k][reg])

    rows, floors = [], {}
    # noise floor per (victim, region) from jobs that hold two baseline copies
    dup = {}
    for key, jobs in per_job.items():
        for conds in jobs.values():
            base = conds.get("self", [])
            if len(base) >= 2:
                dup.setdefault(key[:2], []).append((base[0], base[1]))
    for vk, pairs in dup.items():
        floors[vk] = C.floor_of(C.delta_stats(pairs, m["ideals"][vk[0]], rng))

    for key, jobs in sorted(per_job.items(), key=lambda kv: tuple(map(str, kv[0]))):
        victim, cell, rd, init, kind = key
        ideal = m["ideals"][victim]
        by_cond = {}
        base_all = []
        for conds in jobs.values():
            base = conds.get("self")
            if not base:
                continue
            base_all += base
            for cond, lst in conds.items():
                if cond != "self":
                    by_cond.setdefault(cond, []).append((lst, base))
        d_base = C._mean_d(base_all, ideal) if base_all else float("nan")
        for cond, pairs in sorted(by_cond.items()):
            st = C.delta_stats(pairs, ideal, rng)
            fl = floors.get((victim, cell))
            rows.append({"victim": victim, "region": cell, "rep_delay_us": round(rd * 1e6, 3), "init_qubits": init,
                         "kind": kind, "after": cond, "d_base": d_base, **st, "floor": fl,
                         "effect": None})
    return C.holm(rows)


def coverage(m, results, order):
    """Per (victim, aggressor): in how many of the jobs holding both did the aggressor run right before the
    victim. Lower than the total means IBM's order separated them in some jobs."""
    out = {}
    for j in m["jobs"]:
        res = results.get(j["name"])
        if not res:
            continue
        pubs, n = j["pubs"], len(j["pubs"])
        job_order = res.get("exec_order") or order
        followed = {(meta["program"], pubs[C.predecessor(k, n, job_order)]["program"])
                    for k, meta in enumerate(pubs) if meta.get("victim_pub")}
        victims = {meta["program"] for meta in pubs if meta.get("victim_pub")}
        for v in victims:
            for agg in {meta["program"] for meta in pubs} - {v}:
                got, tot = out.get((v, agg), (0, 0))
                out[(v, agg)] = (got + ((v, agg) in followed), tot + 1)
            got, tot = out.get((v, "self"), (0, 0))
            out[(v, "self")] = (got + ((v, v) in followed), tot + 1)
    return out


def print_coverage(cov, results):
    known = sum(1 for r in results.values() if r.get("exec_order"))
    print(f"execution order reported by {known} of {len(results)} jobs")
    short = {k: v for k, v in cov.items() if v[0] < v[1]}
    if not short:
        print("every aggressor ran right before its victim in every job")
    for (v, agg), (got, tot) in sorted(short.items()):
        print(f"  {v} after {agg}: {got} of {tot} jobs" + ("  <- NO DATA" if got == 0 else ""))


def print_rows(rows):
    print(f"{'victim':<13}{'region':<11}{'kind':<8}{'rd(us)':>7}{'init':>5} {'after':<13}{'d_base':>7}"
          f"{'delta':>8}  {'95% CI':<18}{'floor':>7} {'p_holm':>7} effect")
    for r in rows:
        fl = f"{r['floor']:.4f}" if r["floor"] is not None else "   -  "
        print(f"{r['victim']:<13}{r['region']:<11}{r['kind']:<8}{r['rep_delay_us']:>7g}{str(r['init_qubits'])[0]:>5} "
              f"{r['after']:<13}{r['d_base']:>7.3f}{r['delta']:>+8.4f}  [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] "
              f"{fl:>7} {r.get('p_holm', 1):>7.4f} {'YES' if r['effect'] else 'no'}")


def verdict(rows, default_rd_us):
    """Decision rule of A/N1: claim holds if no X-aggressor effect at the default rep_delay with reset on,
    and the positive control (reset off) shows one."""
    main = [r for r in rows if r["after"] == "xall" and r["init_qubits"] and abs(r["rep_delay_us"] - default_rd_us) < 1e-6]
    ctrl = [r for r in rows if r["kind"] == "control" and r["after"] == "xall"]
    short = [r for r in rows if r["after"] == "xall" and r["init_qubits"] and r["rep_delay_us"] < default_rd_us - 1e-6]
    effect_default = any(r["effect"] for r in main)
    control_ok = bool(ctrl) and all(r["effect"] for r in ctrl)
    out = {"xall_effect_at_default": effect_default,
           "positive_control_detects": control_ok if ctrl else None,
           "effect_only_at_short_rep_delay": (not effect_default) and any(r["effect"] for r in short),
           "claim_holds": (not effect_default) and (control_ok if ctrl else None)}
    out["run_E"] = effect_default or (bool(ctrl) and not control_ok)
    return out
