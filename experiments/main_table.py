"""Rows of the main table (tab:price-main): what hidden labels cost, rules that one can run, and audits without a pilot.

    python3 experiments/main_table.py          # writes results/tables/main_{price,rules,tuning}.tex
    python3 experiments/main_table.py check    # compares them with the stored summaries

Nothing is simulated here. The first part comes from label_price.py and hard_pools.py, the second from runnable_rules.py, the third from
guess_slope.py, proved_scale.py and adaptive_policy.py. Every entry is the smallest and the largest ratio over the 17 cells, with the median
in parentheses. The last column has the largest number of streams, out of 200, with an unsafe threshold in any of these cells and horizons,
for the rule and for its reference. The restarts ran in the first 13 cells only.
"""
import json
import os
import statistics
import sys

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results")
T_GRID = (100_000, 1_000_000, 3_000_000)
CELLS = [f"{j}|{c}" for j in (1, 2, 3, 5) for c in ("0.1", "0.3", "1")] + ["6|0.1", "7|0.1", "7|1", "8|0.1", "8|1"]


GUESSES = ("0.1", "0.2", "1", "5", "10")


def load(name):
    with open(os.path.join(RES, name, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def entry(values):
    lo, hi, mid = min(values), max(values), statistics.median(values)
    return f"{lo:.1f} to {hi:.1f} ({mid:.1f})"


def build():
    price = {**load("label-price-20261222")["grids"]["2000"]["cells"], **load("hard-pools-20261223")["grids"]["2000"]["cells"]}
    rules = load("runnable-rules-20261223")["cells"]
    guess = load("guess-slope-20261223")["cells"]
    restart = load("adaptive-policy-20261223")["cells"]
    proved = load("proved-scale-20261224")["cells"]
    p = lambda m: ([[price[f"{x}|{t}|{m}"]["ratio"] for x in CELLS] for t in T_GRID],
                   *(max(price[f"{x}|{t}|{m}"][k] for x in CELLS for t in T_GRID) for k in ("unsafe", "ref_unsafe")))

    def ratios(source, rules_, ref, key, cells=CELLS):
        """Ratios to the reference, and the largest counts of unsafe streams of the rule and of the reference."""
        most = lambda ms: max(source[x][str(t)][m]["unsafe"] for x in cells for t in T_GRID for m in ms)
        return [[source[x][str(t)][m][key]["ratio"] for x in cells for m in rules_] for t in T_GRID], most(rules_), most((ref,))

    r = lambda m: ratios(rules, (m,), "best", "per_best")
    g = lambda ms: ratios(guess, ms, "batch", "per_batch")
    a = lambda m: ratios(restart, (m,), "batch", "per_batch", CELLS[:13])
    return {
        "main_price": [("Same e-process, union", *p("U")), ("Same e-process, FS", *p("F")), ("Cheapest test on each side", *p("best"))],
        "main_rules": [("Batch of 4{,}800 labels, binomial FS", *r("fixed")), ("Pilot, then \\cref{alg:ac}, union", *r("run_U")),
                       ("Batch, then \\cref{alg:ac}, FS", *r("start_F"))],
        "main_tuning": [("\\cref{alg:ac}, $\\hat\\kappa=\\kappa$", *g(("1",))),
                        ("\\cref{alg:ac}, $\\hat\\kappa$ from $\\kappa/10$ to $10\\kappa$", *g(GUESSES)),
                        ("\\cref{alg:ac}, scale of \\cref{thm:body-upper}, $\\hat\\kappa=\\kappa$", *ratios(proved, ("right",), "batch", "per_batch")),
                        ("Restarts as proved", *a("thm7")), ("Restarts, smaller constants", *a("fo"))],
    }


def text(rows):
    return "".join(f"{name} & " + " & ".join(entry(v) for v in values) + f" & {own} / {ref}\\\\\n" for name, values, own, ref in rows)


def main():
    bad = []
    for name, rows in build().items():
        path = os.path.join(RES, "tables", name + ".tex")
        if len(sys.argv) > 1 and sys.argv[1] == "check":
            with open(path, encoding="utf-8") as f:
                if f.read() != text(rows):
                    bad.append(name)
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text(rows))
            print(text(rows), end="")
    if len(sys.argv) > 1:
        sys.exit("differs: " + ", ".join(bad) if bad else print("PASS: Table 2 matches the summaries"))


if __name__ == "__main__":
    main()
