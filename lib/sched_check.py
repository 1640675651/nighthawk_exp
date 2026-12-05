"""Is each aggressor where the experiment needs it, relative to the victim? (N2, N3)

Checks one PUB's schedule against the 'timing' block that spatial.Frame stores in the PUB's meta:

  reset_gate   the reset ends before the victim's readout starts, and starts before the victim's last gate ends
  reset_ro     the reset overlaps at least 80% of the victim's readout pulses and does not start before
               them (a reset longer than the readout slot starts earlier by the difference, as recorded
               at build time); a reset shorter than the slot must also start with the readout pulse
  stress       gate pulses cover the victim's gates, and the share of its readout recorded at build time
               (whole layers that fit inside the readout; ~95% on the real machines)
  idle_meas, real   the aggressor's readout overlaps the victim's for at least 80% of the shorter of the two
  victim       gate span and the hold before readout equal those of the baseline PUB of the same job

A schedule is a list of rows (name, qubits, start, duration) in any one time unit. Two sources:
  from_timeline()  our own ASAP / ALAP schedule of the circuit, to check the construction before submitting
  from_text()      IBM's scheduler_timing table, saved per PUB by fetch (schedules/<job>_pub<i>.txt)

IBM's table has lines `branch,instruction,channel,t0,duration,pulse`, e.g. `main,cz_45_46,Qubit 45,881,17,play`.
The gate name is the instruction up to the first '_' and the qubits are the numbers after it. Checked
against real tables from ibm_fez (T, 2026-12-01), where one time unit is one dt:
  measure_q  a 180-dt pulse and a 205-dt capture starting 121 dt in; the readout slot is 415 dt
  reset_q    the same readout, then a 6-dt conditional X at +415 (421 dt in total)
  INIT_q / FINI_q   two reset rounds (842 dt) on every used qubit before and after the circuit
A PUB whose rows cannot be matched is reported as 'unparsed' with a sample of its lines, never as ok.
"""
import json
import os
import re

# rows that are not part of the circuit: barriers, delays, and the reset rounds IBM runs on every used
# qubit before (INIT) and after (FINI) the circuit in each shot
SKIP = ("barrier", "delay", "INIT", "FINI")
TOL = 0.05   # of the victim's readout length


def from_timeline(placer, circ, policy):
    return [(n, qs, placer.to_dt(st), placer.to_dt(d)) for n, qs, st, d in placer.timeline(circ, policy)]


def from_text(text):
    rows = []
    for line in text.splitlines():
        w = line.split(",")
        if len(w) != 6 or "shift_phase" in w[0]:
            continue
        try:
            t0, dur = int(w[3]), int(w[4])
        except ValueError:
            continue
        parts = w[1].split("_")
        qs = [int(x) for x in parts[1:] if x.isdigit()]
        if not qs and not w[2].startswith("AWGR"):
            m = re.search(r"(\d+)\s*$", w[2])
            qs = [int(m.group(1))] if m else []
        rows.append((parts[0], qs, t0, dur))
    return rows


def span(rows, qubits, names=None, skip=SKIP, lo=None, hi=None):
    """(first start, last end) of the rows touching `qubits`, or None."""
    sel = [(t0, t0 + d) for n, qs, t0, d in rows
           if d > 0 and n not in skip and set(qs) & qubits and (names is None or n in names)
           and (lo is None or t0 >= lo) and (hi is None or t0 + d <= hi)]
    return (min(a for a, _ in sel), max(b for _, b in sel)) if sel else None


def check(rows, timing):
    """{'status': 'ok' | 'bad' | 'unparsed', ...} for one PUB."""
    V = set(timing["victim_phys"])
    vm = span(rows, V, {"measure"})
    if vm is None:
        return {"status": "unparsed", "why": "no measure rows on the victim qubits"}
    ms, me = vm
    tol = max(1, round(TOL * (me - ms)))
    vg = span(rows, V, skip=SKIP + ("measure",))
    out = {"victim_gates": vg, "victim_measure": vm, "hold": ms - vg[1] if vg else None, "aggs": []}
    status = "ok"
    for a in timing["aggs"]:
        A, kind = set(a["phys"]), a["kind"]
        r = {"kind": kind, "region": a["region"]}
        if kind in ("reset_gate", "reset_ro"):
            w = span(rows, A, {"reset"})
            if w is None:
                return {"status": "unparsed", "why": f"no reset rows on {a['region']}"}
            r["reset"] = w
            if kind == "reset_gate":
                r["ok"] = w[1] <= ms + tol and (vg is None or w[0] < vg[1])
            else:
                # readout pulses (ms..me) are shorter than the readout slot the reset is aligned to, so
                # compare by overlap, not by end time
                early = a.get("early_dt", 0) * (me - ms) / timing["M_dt"]
                overlap = min(w[1], me) - max(w[0], ms)
                r["overlap"] = round(overlap / min(w[1] - w[0], me - ms), 3)
                r["ok"] = w[0] >= ms - early - tol and r["overlap"] >= 0.8
                if a.get("start_aligned"):
                    r["ok"] = r["ok"] and abs(w[0] - ms) <= tol
        elif kind == "stress":
            g = span(rows, A, skip=SKIP + ("measure", "reset"), hi=ms + tol)
            ro = span(rows, A, skip=SKIP + ("measure", "reset"), lo=ms - tol)
            if g is None and ro is None:
                return {"status": "unparsed", "why": f"no gate rows on {a['region']}"}
            cover = (min(ro[1], me) - max(ro[0], ms)) / (me - ms) if ro else 0.0
            r["gate_phase"], r["readout_cover"] = g, round(cover, 3)
            r["ok"] = ((vg is None or (g is not None and g[0] <= vg[0] + tol and g[1] >= vg[1] - tol))
                       and cover >= a.get("readout_cover", 0.8) - TOL)
        else:   # idle_meas, real
            w = span(rows, A, {"measure"})
            if w is None:
                return {"status": "unparsed", "why": f"no measure rows on {a['region']}"}
            r["measure"] = w
            r["overlap"] = round((min(w[1], me) - max(w[0], ms)) / min(w[1] - w[0], me - ms), 3)
            r["ok"] = r["overlap"] >= 0.8
        if not r["ok"]:
            status = "bad"
        out["aggs"].append(r)
    out["status"] = status
    return out


def check_job(pub_rows, metas):
    """Check every PUB of a job and compare each victim's own timeline with its baseline PUB."""
    res = [check(rows, meta["timing"]) if rows is not None and meta.get("timing") else None
           for rows, meta in zip(pub_rows, metas)]
    base = {}
    for r, meta in zip(res, metas):
        if r and r["status"] != "unparsed" and meta["condition"] == "none":
            base.setdefault(meta["victim"], r)
    for r, meta in zip(res, metas):
        b = base.get(meta.get("victim"))
        if not r or r["status"] == "unparsed" or not b:
            continue
        tol = max(1, round(TOL * (b["victim_measure"][1] - b["victim_measure"][0])))
        length = lambda w: w[1] - w[0] if w else 0
        same = (abs(length(r["victim_gates"]) - length(b["victim_gates"])) <= tol
                and abs((r["hold"] or 0) - (b["hold"] or 0)) <= tol
                and abs(length(r["victim_measure"]) - length(b["victim_measure"])) <= tol)
        r["victim_same_as_baseline"] = same
        if not same:
            r["status"] = "bad"
    return res


def selfcheck(placer, jobs):
    """Check every distinct PUB under ASAP and ALAP scheduling. Returns {policy: (ok, total, [failures])}."""
    out = {}
    for policy in ("asap", "alap"):
        ok = total = 0
        bad, seen = [], {}
        for j in jobs:
            metas = [m for _, m in j["pubs"]]
            if not any(m.get("timing") for m in metas):
                continue
            key = tuple(id(c) for c, _ in j["pubs"])
            if key not in seen:
                seen[key] = check_job([from_timeline(placer, c, policy) for c, _ in j["pubs"]], metas)
            for r, m in zip(seen[key], metas):
                if r is None:
                    continue
                total += 1
                ok += r["status"] == "ok"
                if r["status"] != "ok":
                    bad.append((j["name"], m["program"], r))
        out[policy] = (ok, total, bad)
    return out


def report(out_dir, manifest, verbose=True):
    """Check the schedules IBM returned for a fetched run. Returns counts per status and the failures."""
    counts, bad, sample = {"ok": 0, "bad": 0, "unparsed": 0, "missing": 0}, [], None
    for j in manifest["jobs"]:
        metas = j["pubs"]
        if not any(m.get("timing") for m in metas):
            continue
        rows = []
        for i in range(len(metas)):
            path = os.path.join(out_dir, "schedules", f"{j['name']}_pub{i}.txt")
            rows.append(from_text(open(path).read()) if os.path.exists(path) else None)
        for i, (r, m) in enumerate(zip(check_job(rows, metas), metas)):
            if r is None:
                counts["missing"] += 1
                continue
            counts[r["status"]] += 1
            if r["status"] != "ok":
                bad.append({"job": j["name"], "pub": i, "program": m["program"], **r})
            if r["status"] == "unparsed" and sample is None:
                path = os.path.join(out_dir, "schedules", f"{j['name']}_pub{i}.txt")
                sample = open(path).read().splitlines()[:12]
    if verbose and sum(counts.values()):
        print(f"schedule check: {counts}")
        for b in bad[:12]:
            detail = b.get("why") or [a for a in b.get("aggs", []) if not a.get("ok")] or "victim timeline differs from baseline"
            print(f"  {b['status'].upper():<9}{b['job']} pub {b['pub']} {b['program']}: {detail}")
        if sample:
            print("  first lines of an unparsed schedule (adjust sched_check.from_text):")
            for line in sample:
                print("    " + line)
    with open(os.path.join(out_dir, "schedule_check.json"), "w") as f:
        json.dump({"counts": counts, "bad": bad}, f, indent=1, default=str)
    return counts, bad
