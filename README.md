# Nighthawk experiments

Each command below submits jobs to IBM's `ibm_phoenix` machine (A and S2: `ibm_fez`), downloads the raw results and writes one file. Send us that file. Nothing is analyzed on your side.

## Setup (once)

You need Python 3.11 or 3.12 and your own IBM Quantum account: an API key and the CRN of an instance that can use `ibm_phoenix` and, for A and S2, `ibm_fez`. Both are on quantum.cloud.ibm.com (the API key on the dashboard, the CRN on the Instances page). The runs are billed to that instance, about 9 minutes of QPU time in total. Experiment S2 needs a plan with session mode (IBM's free Open plan does not have it).

```sh
cd nighthawk_exp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp ibm.env.example ibm.env      # then paste your API key and CRN into ibm.env
python nighthawk.py selftest    # must end with SELFTEST PASSED
```

In every new terminal, run `cd nighthawk_exp` and `source .venv/bin/activate` first.

## Experiments

| Experiment | Command | Deliverable | When |
|---|---|---|---|
| pre-N1 | `python nighthawk.py run pre-n1` | `pre-N1.tar.gz` | First |
| pre-N2N3 | `python nighthawk.py run pre-n2n3` | `pre-N2N3.tar.gz` | First |
| N1 | `python nighthawk.py run n1` | `N1.tar.gz` | After we confirm pre-N1 |
| N2 and N3 | `python nighthawk.py run n2n3` | `N2N3.tar.gz` | After we confirm pre-N2N3 |
| S1 | `python nighthawk.py run s1` | `S1.tar.gz` | Any time |
| A | `python nighthawk.py run a` | `A.tar.gz` | Any time (runs on `ibm_fez`) |
| S2 | `python nighthawk.py run s2` | `S2.tar.gz` | Any time, but not while A is running. Keep the script running until it prints `DELIVERABLE`: it waits for each job in turn |

Every command prints its estimated cost and asks you to type `yes` before it submits. It then waits for IBM, which can take minutes to hours, and ends with `DELIVERABLE: <file name>`. The file appears in this folder only when every result has been downloaded.

## Local simulation (optional)

To rehearse a run without an IBM account or any cost, replace `run` with `sim`, for example `python nighthawk.py sim n1`, or `python nighthawk.py sim all` for every experiment (about 2 minutes). It writes the same deliverable with `-SIM` in its name, such as `N1-SIM.tar.gz`. Simulated files don't count as the real ones.

## Rules

- **Interrupted run** (Ctrl-C, laptop sleep, lost network): don't run the command again. Run `python nighthawk.py resume`, as often as needed, until the deliverable appears.
- **Anything else goes wrong:** run `python nighthawk.py pack` and send us `nighthawk_all.tar.gz` with what you saw.
- **Don't send us `ibm.env`.** It holds your credentials, and the deliverables never include it.
