"""Experiment N1: time interleaving on Nighthawk (Real-Hardware Experiments/N1-time-interleaving-nighthawk.md).

Jobs, for each repetition, at the backend's default rep_delay (1 us; the 0 and 250 us cases were dropped):
  probe and cat_state_n4 on the best and worst 2x2 cells:  [V, basis_trotter_n4, V, xall, V, V]
  qaoa_n6 on the best and worst 2x4 blocks:                [V, hhl_n7, V, xall, V, V]
plus one positive-control job on the cells: [probe, xall, probe, probe], init_qubits=False, default rep_delay.
"""
import common as C
import interleave as IL

MACHINE = "nighthawk"
DEFAULT_BACKEND = "ibm_phoenix"   # ibm_chicago is the other Nighthawk
SHOTS, REPS = 4000, 3
CELL_VICTIMS = ["probe", "cat_state_n4"]
BLOCK_VICTIMS = ["qaoa_n6"]


def add_args(p):
    p.add_argument("--rep-delays", nargs="+", type=float, default=None,
                   help="rep_delays in s (default: the backend default only)")
    p.add_argument("--no-blocks", action="store_true", help="skip qaoa_n6 on 2x4 blocks")
    p.add_argument("--no-control", action="store_true")


def blocks(target, dead, off):
    """2x4 blocks made of two horizontally adjacent 2x2 cells, keyed by the left cell."""
    out = {}
    for i in range(C.NH_ROWS // 2):
        for j in range(C.NH_COLS // 2 - 1):
            out[(i, j)] = C.nh_rect(2 * i, 2 * j, 2, 4, target, dead, off, name=f"block({i},{j})")
    return out


def build(placer, a, dead, off):
    t = placer.target
    cells = C.nh_cells(t, dead, off)
    cregions = [cells[k] for k in C.pick_spread(cells, 2, C.grid_adjacent)]
    default, minimum = C.rep_delays(placer.backend, MACHINE)
    delays = a.rep_delays or [default]
    jobs = []
    bregions = []
    if not a.no_blocks:
        blks = blocks(t, dead, off)
        badj = lambda x, y: abs(x[0] - y[0]) <= 1 and abs(x[1] - y[1]) <= 2   # blocks span 2 cells
        bregions = [blks[k] for k in C.pick_spread(blks, 2, badj)]
    for rd in delays:
        for r in range(a.reps):
            for v in CELL_VICTIMS:
                jobs.append(IL.cyclic_job(placer, f"{v}_{rd * 1e6:g}us_r{r}", v, ["basis_trotter_n4", "xall"],
                                          cregions, rd))
            for v in ([] if a.no_blocks else BLOCK_VICTIMS):
                jobs.append(IL.cyclic_job(placer, f"{v}_{rd * 1e6:g}us_r{r}", v, ["hhl_n7", "xall"], bregions, rd))
    if not a.no_control:
        jobs.append(IL.paired_job(placer, "control", ["probe"], "xall", {"probe": cregions}, default,
                                  init_qubits=False, kind="control"))
    victims = CELL_VICTIMS + ([] if a.no_blocks else BLOCK_VICTIMS)
    n_bits = {v: (4 if v == "probe" else C.qasmbench(v).num_clbits) for v in victims}
    info = {"regions": {r["name"]: r for r in cregions + bregions}, "ideals": IL.ideals_for(victims, n_bits),
            "default_rep_delay": default, "min_rep_delay": minimum}
    return jobs, info


def analyze(m, results, a, rng):
    rows = IL.analyze(m, results, a.pub_order, rng)
    IL.print_rows(rows)
    IL.print_coverage(IL.coverage(m, results, a.pub_order), results)
    v = IL.verdict(rows, m["default_rep_delay"] * 1e6)
    print("\nverdict:", {k: v[k] for k in ("xall_effect_at_default", "positive_control_detects",
                                         "effect_only_at_short_rep_delay", "claim_holds")})
    return {"rows": rows, "verdict": v}
