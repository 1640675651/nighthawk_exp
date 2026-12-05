"""Experiment T: timing test for N2 / N3 (run it before them).

The real N2 / N3 circuits for two victims, one repetition, few shots. The results are not analyzed for
fidelity; the point is the compiled schedule IBM returns with each PUB (scheduler timing), which
sched_check compares with what the experiment needs: resets during the victim's gates or readout,
stress covering the victim, readouts coinciding, and the victim's own timeline equal in every condition.

Nighthawk: N3's conditions plus N2's resets for cat_state_n4 and ramsey (1 job, ~3 s billed).
Heron: N2's conditions for ghz7 and ramsey (1 job, ~2 s billed).
"""
import argparse

import exp_n2
import exp_n3
import sched_check as SC

MACHINE = None   # both; decided by --backend
DEFAULT_BACKEND = "ibm_phoenix"   # ibm_chicago is the other Nighthawk
SHOTS, REPS = 100, 1


def add_args(p):
    p.add_argument("--victim-cell", type=int, nargs=2, default=None, metavar=("I", "J"))
    p.add_argument("--ramsey-t", type=float, default=10e-6)


def build(placer, a, dead, off):
    if placer.target.num_qubits == 156:
        b = argparse.Namespace(victim_cell=a.victim_cell, victims=["ghz7", "ramsey"], ramsey_t=a.ramsey_t, reps=1)
        return exp_n2.build(placer, b, dead, off)
    b = argparse.Namespace(victims=["cat_state_n4", "ramsey"], victim_cells=1, victim_cell=a.victim_cell,
                           conditions=None, no_n2=False, no_pack=False, ramsey_t=a.ramsey_t, reps=1)
    return exp_n3.build(placer, b, dead, off)


def analyze(m, results, a, rng):
    counts, bad = SC.report(a.out, m, verbose=False)   # run.py prints the same check for every spatial run
    good = counts["ok"] > 0 and not (counts["bad"] or counts["unparsed"] or counts["missing"])
    print("\ntiming test:", "PASSED: IBM's schedule matches the design" if good else
          "NOT PASSED: see the schedule check above before running N2 / N3")
    return {"counts": counts, "bad": bad, "passed": good}
