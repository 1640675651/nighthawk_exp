"""Spatial experiments (N2 reset disturbance, N3 coupled-cell crosstalk): shared build and analysis.

Each PUB is one condition: the victim program on its region (register 'v') plus aggressors on
other regions (registers g0, g1, ... when they measure), laid out by Frame so that the aggressor's
position in time relative to the victim does not depend on the scheduler. Every job carries the
'none' condition twice; the difference between the two copies is the noise floor.
"""
import math

import common as C

N3_INJECT = {"n3_2", "n3_6", "reset1"}   # worst cases that get the synthetic disturbance in sim


def victim_local(placer, victim, region, ramsey_t):
    if victim == "ramsey":
        return placer.local("ramsey", region, t=ramsey_t)
    if victim == "probe":
        return placer.local("probe", region)
    return placer.local(victim, region)


def victim_ideal(victim, n):
    if victim == "probe":
        return {"0" * n: 1.0}
    if victim == "ramsey":
        return {"1" * n: 1.0}   # sx . sx = X on every qubit
    return C.ideal_dist(C.ghz(int(victim[3:])) if victim.startswith("ghz") else C.qasmbench(victim))


def victim_bits(victim, n):
    if victim in ("probe", "ramsey"):
        return n
    return (C.ghz(int(victim[3:])) if victim.startswith("ghz") else C.qasmbench(victim)).num_clbits


# ---------------------------------------------------------------- framed conditions

def split_final_measure(local):
    """(gates without measurements, [(qubit, clbit)]) of a circuit whose measurements are all final."""
    from qiskit import QuantumCircuit
    body = QuantumCircuit(local.num_qubits, name=local.name)
    meas, measured = [], set()
    for inst in local.data:
        qs = [local.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            meas.append((qs[0], local.find_bit(inst.clbits[0]).index))
            measured.add(qs[0])
        elif measured & set(qs):
            if inst.operation.name != "barrier":
                raise ValueError(f"{local.name}: gate after a measurement")
        else:
            body.append(inst.operation, qs)
    return body, meas


def stress_body(region, layers):
    """Alternating CZ layers around the region with X on every qubit between them; no measurement."""
    from qiskit import QuantumCircuit
    c = QuantumCircuit(len(region["phys"]), name="stress")
    C.Placer._stress(c, region["local_edges"], layers)
    return c


class Frame:
    """Every condition of one victim on one region, built so the scheduler cannot move the aggressor.

    A PUB has two phases separated by a barrier over all its qubits:

        gate phase, S dt on every track        |  readout phase, M dt
        victim:    gates, then hold up to S    |  measure
        aggressor: body, padded to S           |  body that ends with the readout

    S is the longest gate-phase body of any condition of this victim, so the victim's own timeline
    (gates, hold, measure) is identical in every condition, the baseline included. Every track fills
    its phase, so scheduling as soon or as late as possible gives the same result.

    Aggressor kinds (one or more per condition):
      stress      CZ/X layers covering the victim's gates (depth chosen per region), and again during
                  its readout
      real        a real circuit: its gates in the gate phase, its readout with the victim's
      idle_meas   idle, then measured together with the victim
                  (readouts have one length on the real machines; if an aggressor's is shorter it is
                  delayed to end with the victim's; a longer one would shift the victim, and the
                  construction check in sched_check then fails)
      reset_gate  reset during the victim's gates (centred in them; from the start if they are shorter
                  than a reset)
      reset_ro    reset during the victim's readout. These qubits stay outside the barrier. A reset
                  shorter than the readout slot M starts with the readout (delay S, reset, delay M - R),
                  because the readout pulse sits at the start of the slot and the slot ends with idle
                  time (phoenix: pulse 0-150, capture 112-287 of 335 dt). A longer one ends with the
                  readout (delay S + M - R, reset) and so covers all of it (fez: 421 vs 415 dt)
    """

    def __init__(self, placer, victim, vlocal, vregion):
        self.p, self.victim, self.vlocal, self.V = placer, victim, vlocal, vregion
        self.body, self.meas = split_final_measure(vlocal)
        self.vq = vregion["phys"][:vlocal.num_qubits]
        self.G = self._dur(self.body, vregion)
        self.M = max(self._op("measure", self.vq[q]) for q, _ in self.meas)
        self.conds = {"none": {"aggs": [], "inject": False}}
        self.S, self.L, self.Lro = None, {}, {}
        self._pubs, self._sd = {}, {}

    def add(self, name, *aggs, inject=False):
        """aggs: (kind, region) or ("real", region, local circuit)."""
        self.conds[name] = {"aggs": [tuple(a) + (None,) * (3 - len(a)) for a in aggs], "inject": inject}

    # ---- durations in dt
    def _op(self, name, q):
        from qiskit.circuit import Measure, Reset
        return self.p.to_dt(self.p.op_duration({"measure": Measure, "reset": Reset}[name](), (q,)))

    def _dur(self, body, region):
        if not body.data:
            return 0
        return self.p.to_dt(self.p.duration(self.p.pub([(body, region, None)])))

    def _stress(self, region, layers):
        key = (region["name"], layers)
        if key not in self._sd:
            self._sd[key] = self._dur(stress_body(region, layers), region)
        return self._sd[key]

    def finish(self):
        """Fix the stress depth and the gate-phase length S from all conditions added so far."""
        aggs = [a for c in self.conds.values() for a in c["aggs"]]
        stress = {r["name"]: r for kind, r, _ in aggs if kind == "stress"}
        lengths = [self.G]
        self.L, self.Lro = {}, {}
        for name, r in stress.items():
            layer = self._stress(r, 2) / 2
            L = max(2, 2 * int(self.G / layer / 2))      # shallowest even depth that covers the victim's gates
            while self._stress(r, L) < self.G:
                L += 2
            k = max(1, int(self.M / layer))               # deepest stress that still fits inside the readout
            while k > 1 and self._stress(r, k) > self.M:
                k -= 1
            self.L[name], self.Lro[name] = L, k
            lengths.append(self._stress(r, L))
        for kind, r, extra in aggs:
            if kind == "real":
                lengths.append(self._dur(split_final_measure(extra)[0], r))
            elif kind == "reset_gate":
                lengths.append(max(self._op("reset", q) for q in r["phys"]))
        self.S = max(lengths)
        return self

    # ---- building
    @staticmethod
    def _pad(qc, qubits, n_dt):
        if n_dt < 0:
            raise ValueError(f"{qc.name}: a track is {-n_dt} dt longer than its phase")
        if n_dt >= 2:
            qc.barrier(qubits)
            qc.delay(n_dt, qubits, unit="dt")

    def pub(self, name):
        """(circuit, meta) of one condition; 'none' is the baseline."""
        if name in self._pubs:
            circ, meta = self._pubs[name]
            return circ, dict(meta)
        from qiskit import ClassicalRegister, QuantumCircuit
        S, G, M = self.S, self.G, self.M
        qc = QuantumCircuit(self.p.target.num_qubits, name=f"{self.victim}|{name}")
        cr = ClassicalRegister(self.vlocal.num_clbits, "v")
        qc.add_register(cr)
        involved, regs, tinfo, readout = list(self.V["phys"]), ["v"], [], []
        used_q = list(self.V["phys"])

        qc.compose(self.body, qubits=self.vq, inplace=True)
        self._pad(qc, self.V["phys"], S - G)
        for k, (kind, region, extra) in enumerate(self.conds[name]["aggs"]):
            ph = region["phys"]
            if set(ph) & set(used_q):
                raise ValueError(f"{qc.name}: regions overlap at {sorted(set(ph) & set(used_q))}")
            used_q += ph
            if kind != "reset_ro":
                involved += ph
            info = {"kind": kind, "region": region["name"], "phys": list(ph)}
            if kind == "stress":
                L = self.L[region["name"]]
                qc.compose(stress_body(region, L), qubits=ph, inplace=True)
                self._pad(qc, ph, S - self._stress(region, L))
                info["layers"], info["layers_readout"] = L, self.Lro[region["name"]]
                info["readout_cover"] = round(min(1.0, self._stress(region, info["layers_readout"]) / M), 3)
            elif kind == "real":
                body, meas = split_final_measure(extra)
                used = ph[:extra.num_qubits]
                qc.compose(body, qubits=used, inplace=True)
                self._pad(qc, used, S - self._dur(body, region))
                info["program"] = extra.name
            elif kind == "reset_gate":
                R = max(self._op("reset", q) for q in ph)
                lead = (G - R) // 2 if G >= R else 0
                if lead >= 2:
                    qc.delay(lead, ph, unit="dt")
                else:
                    lead = 0
                qc.reset(ph)
                self._pad(qc, ph, S - lead - R)
                info["lead_dt"], info["reset_dt"] = lead, R
            elif kind == "reset_ro":
                starts = []
                for q in ph:
                    Rq = self._op("reset", q)
                    if Rq < M:                    # starts with the readout; padded so ASAP == ALAP
                        qc.delay(S, q, unit="dt")
                        qc.reset(q)
                        qc.delay(M - Rq, q, unit="dt")
                    else:                         # ends exactly with the readout slot
                        qc.delay(S + M - Rq, q, unit="dt")
                        qc.reset(q)
                    starts.append(Rq < M)
                info["start_aligned"] = all(starts)
                # a reset longer than the readout starts this much before it
                info["early_dt"] = max(0, max(self._op("reset", q) for q in ph) - M)
            elif kind != "idle_meas":
                raise ValueError(kind)
            readout.append((k, kind, region, extra))
            tinfo.append(info)

        qc.barrier(involved)
        for q, c in self.meas:
            qc.measure(self.vq[q], cr[c])
        for (k, kind, region, extra), info in zip(readout, tinfo):
            ph = region["phys"]
            if kind == "stress":
                Lr = self.Lro[region["name"]]
                lead = M - self._stress(region, Lr)
                if lead >= 2:
                    qc.delay(lead, ph, unit="dt")
                qc.compose(stress_body(region, Lr), qubits=ph, inplace=True)
            elif kind in ("idle_meas", "real"):
                meas = [(q, q) for q in range(len(ph))] if kind == "idle_meas" else split_final_measure(extra)[1]
                gr = ClassicalRegister(max(c for _, c in meas) + 1, f"g{k}")
                qc.add_register(gr)
                regs.append(gr.name)
                for q, c in meas:
                    lead = M - self._op("measure", ph[q])   # a shorter readout ends with the victim's
                    if lead >= 2:
                        qc.delay(lead, ph[q], unit="dt")
                    qc.measure(ph[q], gr[c])
        meta = {"program": f"{self.victim}|{name}", "victim": self.victim, "condition": name, "regs": regs,
                "victim_regs": ["v"], "inject": self.conds[name]["inject"], "vcell": self.V["name"],
                "timing": {"S_dt": S, "G_dt": G, "M_dt": M, "victim_phys": list(self.vq), "aggs": tinfo}}
        self._pubs[name] = (self.p.finalize(qc), meta)
        return self._pubs[name][0], dict(meta)


def add_resets(frame, regions):
    """N2 conditions: reset every qubit of a region during the victim's gates, and during its readout."""
    for cond, region in regions.items():
        frame.add(cond, ("reset_gate", region), inject=cond in N3_INJECT)
        frame.add(cond + "_ro", ("reset_ro", region))


def check_distances(adj, vregion, expect):
    """expect: {name: (region, min_links, max_links)}; raises if a region sits at the wrong distance."""
    got = {}
    for name, (region, lo, hi) in expect.items():
        d = C.distance(adj, vregion["phys"], region["phys"])
        got[name] = d
        if not (lo <= d <= hi):
            raise SystemExit(f"{name} ({region['name']}) is {d} links from the victim; expected {lo}-{hi}")
    return got


# ---------------------------------------------------------------- Nighthawk positions

def nh_victim_cells(placer, dead, off, k=1, override=None):
    """Victim 2x2 cells with usable up/down/left/right neighbours, a usable cell shifted one column past
    the right neighbour (2 links), and a usable far cell (>= 5 links)."""
    t = placer.target
    cells = C.nh_cells(t, dead, off)
    adj = C.coupling_graph(t)
    cands = []
    for (i, j), v in cells.items():
        if override and (i, j) != tuple(override):
            continue
        if not v["usable"]:
            continue
        nb = {d: cells.get(p) for d, p in (("right", (i, j + 1)), ("up", (i - 1, j)),
                                           ("down", (i + 1, j)), ("left", (i, j - 1)))}
        if any(r is None or not r["usable"] for r in nb.values()):
            continue
        # the 1-link aggressor sits on the right neighbour and the 2-link one a column further right;
        # if that column is unusable, mirror both to the left
        for side, c0 in (("right", 2 * j + 3), ("left", 2 * j - 3)):
            shifted = C.nh_rect(2 * i, c0, 2, 2, t, dead, off, name=f"rect({2 * i},{c0})")
            if shifted is not None and shifted["usable"]:
                break
        else:
            continue
        used = set(v["phys"]) | {q for r in nb.values() for q in r["phys"]} | set(shifted["phys"])
        far = [c for c in cells.values() if c["usable"] and not (set(c["phys"]) & used)
               and C.distance(adj, v["phys"], c["phys"]) >= 5]
        if not far:
            continue
        far = min(far, key=lambda c: c["score"])
        nb = dict(nb, side=nb[side])   # 'side' = the neighbour the 1-link conditions use
        cands.append({"victim": v, "neighbours": nb, "shifted": shifted, "far": far, "side": side})
    if not cands:
        raise SystemExit("no victim cell with usable neighbours, shifted cell and far cell")
    cands.sort(key=lambda c: c["victim"]["score"])
    out = cands[:k]
    for c in out:
        c["distances"] = check_distances(adj, c["victim"], {
            "side": (c["neighbours"]["side"], 1, 1),
            "right": (c["neighbours"]["right"], 1, 1), "up": (c["neighbours"]["up"], 1, 1),
            "down": (c["neighbours"]["down"], 1, 1), "left": (c["neighbours"]["left"], 1, 1),
            "shifted": (c["shifted"], 2, 2), "far": (c["far"], 5, math.inf)})
    return out


# ---------------------------------------------------------------- analysis

def analyze(m, results, rng):
    per = {}
    for j in m["jobs"]:
        res = results.get(j["name"])
        if not res:
            continue
        for k, meta in enumerate(j["pubs"]):
            key = (meta["vcell"], meta["victim"])
            per.setdefault(key, {}).setdefault(j["name"], {}).setdefault(meta["condition"], []).append(
                res["pubs"][k]["v"])
    rows = []
    for key, jobs in sorted(per.items()):
        ideal = m["ideals"][key[1]]
        dup, by_cond, bases = [], {}, []
        for conds in jobs.values():
            base = conds.get("none", [])
            if not base:
                continue
            if len(base) >= 2:
                dup.append((base[0], base[1]))
            bases += base
            for cond, lst in conds.items():
                if cond != "none":
                    by_cond.setdefault(cond, []).append((lst, base))
        floor = C.floor_of(C.delta_stats(dup, ideal, rng))
        d_base = C._mean_d(bases, ideal) if bases else float("nan")
        for cond, pairs in sorted(by_cond.items()):
            st = C.delta_stats(pairs, ideal, rng)
            rows.append({"vcell": key[0], "victim": key[1], "condition": cond, "d_base": d_base, **st,
                         "floor": floor, "effect": None})
    return C.holm(rows)


def position_matched(m, results, cap=6):
    """Post-hoc check for a stress aftereffect, and effects that do not depend on where the baselines ran.

    Inside one shot IBM runs a job's circuits one after another (in the order its metadata reports). On
    phoenix (Dec 4) a four-neighbour stress circuit left an aftereffect on the next few Ramsey circuits
    (~100 us), and N3's Ramsey baselines always ran right after one, so the planned analysis compared every
    condition with inflated baselines. Here each circuit gets its distance, in circuits, from the last
    circuit with the job's heaviest stress (most stressed qubits), capped at `cap`. A condition's effect is
    its d minus the mean d of the non-stress circuits of the same victim at the same distance
    (excluding the condition itself; all non-stress circuits if none is at that distance). Also reported:
    non-stress circuits 1-2 circuits after the heavy stress minus those 4 or more after (the aftereffect).
    Effects come with a standard error over their circuits, no floor and no multiple-test correction."""
    import numpy as np
    stressed = lambda meta: sum(len(a["phys"]) for a in (meta.get("timing") or {}).get("aggs", []) if a["kind"] == "stress")
    per = {}
    for j in m["jobs"]:
        res = results.get(j["name"])
        if not res:
            continue
        pubs, n = j["pubs"], len(j["pubs"])
        order = res.get("exec_order") or list(range(n))
        load = [stressed(p) for p in pubs]
        heavy = max(load, default=0)
        for k, i in enumerate(order):
            meta = pubs[i]
            dist = cap
            if heavy:
                for back in range(1, n):
                    if load[order[(k - back) % n]] == heavy:
                        dist = min(back, cap)
                        break
            d = C._mean_d([res["pubs"][i]["v"]], m["ideals"][meta["victim"]])
            per.setdefault((meta["vcell"], meta["victim"]), []).append((meta["condition"], dist, d, load[i] > 0))
    out = {}
    for (vcell, victim), rows in sorted(per.items()):
        ref = [(c, dist, d) for c, dist, d, st in rows if not st]
        near = [d for _, dist, d in ref if dist <= 2]
        far = [d for _, dist, d in ref if dist >= 4]
        effects = {}
        for cond in sorted({c for c, *_ in rows if c != "none"}):
            vals = []
            for c, dist, d, _ in rows:
                if c != cond:
                    continue
                pool = [dd for cc, di, dd in ref if di == dist and cc != cond] or [dd for cc, _, dd in ref if cc != cond]
                if pool:
                    vals.append(d - float(np.mean(pool)))
            if vals:
                effects[cond] = {"delta": float(np.mean(vals)), "n": len(vals),
                                 "se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else None}
        out[f"{vcell}|{victim}"] = {
            "vcell": vcell, "victim": victim, "effects": effects,
            "aftereffect": {"near_minus_far": float(np.mean(near) - np.mean(far)) if near and far else None,
                            "n_near": len(near), "n_far": len(far), "stress_present": any(st for *_, st in rows)}}
    return out


def print_position_matched(pm, labels):
    print("\nposition-matched (post hoc): effect vs non-stress circuits at the same distance from the heaviest stress")
    for key, v in pm.items():
        a = v["aftereffect"]
        if a["near_minus_far"] is not None:
            after = f"aftereffect {a['near_minus_far']:+.4f} (1-2 vs 4+ circuits after, n {a['n_near']}/{a['n_far']})"
        elif not a.get("stress_present", True):
            after = "no stress circuit in these jobs: nothing to match (effects equal the planned ones up to the baseline pool)"
        else:
            after = "aftereffect not measurable (no non-stress circuit both near and far)"
        print(f"  {v['vcell']} {v['victim']}: {after}")
        for cond, e in v["effects"].items():
            se = f" +- {e['se']:.4f}" if e["se"] is not None else ""
            print(f"      {labels.get(cond, cond):<34}{e['delta']:+.4f}{se}  (n {e['n']})")


def print_rows(rows, labels):
    print(f"{'victim cell':<13}{'victim':<14}{'condition':<34}{'d_base':>7}{'delta':>9}  {'95% CI':<19}{'floor':>7} {'p_holm':>7} effect")
    for r in rows:
        fl = f"{r['floor']:.4f}" if r["floor"] is not None else "   -  "
        print(f"{r['vcell']:<13}{r['victim']:<14}{labels.get(r['condition'], r['condition']):<34}{r['d_base']:>7.3f}"
              f"{r['delta']:>+9.4f}  [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] {fl:>7} {r.get('p_holm', 1):>7.4f} {'YES' if r['effect'] else 'no'}")
