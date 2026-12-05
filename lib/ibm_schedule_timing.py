"""IBM scheduler timing (experimental): ask the compiler for each PUB's instruction schedule and save it.

Before submitting:   enable(sampler)
After the job:       summaries = save(result, out_dir, prefix)   # one entry per PUB, None if absent
Plot (needs plotly): from qiskit_ibm_runtime.visualization import draw_circuit_schedule_timing
                     draw_circuit_schedule_timing(circuit_schedule=open(path).read()).show()

The schedule comes back in result[i].metadata["compilation"]["scheduler_timing"]["timing"] as a
text table, one instruction per line:  branch,instruction,channel,t0,duration,pulse
Times are controller cycles; a cycle's length in seconds is backend-specific, so summaries keep
cycles and per-gate durations, which can be matched against backend.target durations.

IBM calls the feature beta (guide: docs/guides/visualize-circuit-timing). The times are the
compiled circuit, not billed time. The option must be set when the job is submitted.
"""
import json
import os
import statistics

READOUT_PREFIX = "AWGR"  # readout channels, as in qiskit_ibm_runtime.utils.circuit_schedule


def enable(sampler):
    """Turn on scheduler timing, keeping any other experimental options already set."""
    exp = sampler.options.experimental
    exp = dict(exp) if isinstance(exp, dict) else {}
    execution = dict(exp.get("execution", {}))
    execution["scheduler_timing"] = True
    exp["execution"] = execution
    sampler.options.experimental = exp


def extract(pub_result):
    """The raw schedule of one PUB, or None if the job was run without the option."""
    try:
        timing = pub_result.metadata["compilation"]["scheduler_timing"]["timing"]
    except (KeyError, TypeError, AttributeError):
        return None
    return timing if isinstance(timing, str) else json.dumps(timing)


def summarize(text):
    """Duration and per-gate cycle counts of one schedule; None if it cannot be parsed."""
    rows = []
    for line in text.splitlines():
        w = line.split(",")
        if len(w) != 6 or "shift_phase" in w[0]:
            continue
        try:
            rows.append((w[0], w[1], w[2], int(w[3]), int(w[4])))
        except ValueError:
            continue
    if not rows:
        return None
    start = min(r[3] for r in rows)
    end = max(r[3] + r[4] for r in rows)
    readout = [r for r in rows if r[2].startswith(READOUT_PREFIX)]
    gates = {}
    for _, instr, _, _, dur in rows:
        if dur > 0 and instr != "barrier":
            gates.setdefault(instr.split("_")[0], []).append(dur)
    return {
        "instructions": len(rows),
        "channels": len({r[2] for r in rows}),
        "duration_cycles": end - start,
        "readout_start_cycles": min(r[3] for r in readout) - start if readout else None,
        "readout_cycles": end - min(r[3] for r in readout) if readout else None,
        "gate_cycles_median": {g: statistics.median(d) for g, d in sorted(gates.items())},
    }


def save(result, out_dir, prefix="schedule"):
    """Write each PUB's schedule to <out_dir>/<prefix>_pub<i>.txt and return per-PUB summaries."""
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for i, pub in enumerate(result):
        text = extract(pub)
        if text is None:
            out.append(None)
            continue
        path = os.path.join(out_dir, f"{prefix}_pub{i}.txt")
        with open(path, "w") as f:
            f.write(text)
        s = summarize(text) or {}
        s["file"] = path
        out.append(s)
    return out
