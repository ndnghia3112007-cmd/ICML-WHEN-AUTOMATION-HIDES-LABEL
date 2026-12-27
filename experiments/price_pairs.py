"""What hidden labels cost when both learners pay for labels in the same way, and the value of every cell.

    python3 experiments/price_pairs.py summary     # summary.json, tables/cells_*.tex and figures/fig4-price.tex
    python3 experiments/price_pairs.py check       # recomputes them and compares

Nothing is simulated here, and the question was asked after the runs (README.md of results/price-pairs-20261227; Markdown notes are not
part of the archive). Full feedback, as run in label_price.py, defers every item until its first certificate, so its first labels cost one
round of the best safe coverage each. The best batch buys its labels at price c. Here a batch of n labels comes from n rounds of full
deferral instead: its cost is n C* + (T - n) max(C* - F(tau), 0), which does not depend on c. The test and the size are chosen on the first
half of the streams and every number comes from the other half, with the same bootstrap of whole streams as in label_price.py.
"""
import json
import os
import sys

import numpy as np

import hard_pools as HP
import label_price as LP
import run_e2 as R2

OUT = os.path.join(LP.RES, "price-pairs-20261227")
FIG = os.path.join(LP.HERE, "..", "figures", "fig4-price.tex")
POOLS = (1, 2, 3, 5, 6, 7, 8)                    # the seven pairs of pool and budget that have an unsafe threshold
NAMES = {1: "Banking77, TF-IDF", 2: "Banking77, BGE", 3: "CLINC150, TF-IDF", 5: "CivilComments, TF-IDF",
         6: "TicketRouter, 5\\%", 7: "TicketRouter, 3\\%", 8: "TicketWorkflow, 5\\%"}
WORD = {1: "One", 2: "Two", 3: "Three", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
CELLS = [(j, c) for j in POOLS for c in (LP.PRICES[j] if j in LP.PRICES else HP.PRICES)]
K, REPS = LP.GRIDS[0], LP.REPS


def pool(j, recs):
    """Deferred batch over full feedback, with the cheapest test on each side and with the same e-process and union bound."""
    ph = LP.setup(j, K)[0]
    gap, star = np.maximum(ph["oracle_coverage"] - ph["coverage"], 0.), float(ph["oracle_coverage"])
    grids, ns, half = [r["grids"][str(K)] for r in recs], np.array(recs[0]["sizes"]), len(recs) * LP.CHUNK // 2
    kb = {x: np.concatenate([np.asarray(g["batch"][x]) for g in grids], 1) for x in "UFB"}
    W = np.random.default_rng([LP.SEED, j, K, 30]).multinomial(half, np.full(half, 1 / half), size=REPS) / half
    out = {}
    for T in LP.T_GRID:
        full = {m: np.concatenate([np.asarray(g["online"][str(T)][m]["short"], float) for g in grids]) for m in "UFB"}
        fit = ns[ns <= T // 2][:, None]
        cost = {x: star * fit + (T - fit) * gap[kb[x][:len(fit)]] for x in "UFB"}
        for arm, tests in (("best", "UFB"), ("U", "U")):
            x = min(tests, key=lambda m: cost[m][:, :half].mean(1).min())
            i = int(np.argmin(cost[x][:, :half].mean(1)))
            m = min(tests, key=lambda m: full[m][:half].mean())
            a, b = cost[x][i, half:], full[m][half:]
            out[f"{j}|{T}|{arm}"] = dict(ratio=float(a.mean() / b.mean()), ci=LP.ci((W @ a) / (W @ b)), points=100 * float(a.mean()) / T,
                                         n=int(fit[i, 0]), test=x, ref=m, unsafe=int(ph["unsafe"][kb[x][i]][half:].sum()))
    return out


def stored(name):
    return R2.read_json(os.path.join(LP.RES, name, "summary.json"))


def summarise():
    cells = {}
    with HP.registered():
        for j in POOLS:
            hard = j in HP.POOLS
            cells.update(pool(j, LP.load(HP.OUT if hard else LP.OUT, j, HP.CHUNKS if hard else LP.CHUNKS[j])))
    return LP.rounded(dict(design="README.md; added after the runs", deferred=cells,
                           source={f"results/{n}/summary.json": R2.sha256_file(os.path.join(LP.RES, n, "summary.json")) for n in STUDIES}))


STUDIES = ("label-price-20261222", "hard-pools-20261223", "runnable-rules-20261223", "matched-pilot-20261224", "guess-slope-20261223",
           "proved-scale-20261224", "adaptive-policy-20261223")


def bought():
    return {**stored(STUDIES[0])["grids"][str(K)]["cells"], **stored(STUDIES[1])["grids"][str(K)]["cells"]}


def show(x):
    f = lambda v: f"{v:.2f}" if v < 9.95 else f"{v:.1f}"
    return f"{f(x['ratio'])} [{f(x['ci'][0])}, {f(x['ci'][1])}]"


def tables(s):
    price, rules, pairs = bought(), stored(STUDIES[2])["cells"], stored(STUDIES[3])["cells"]
    guess, proved, restart = (stored(n)["cells"] for n in STUDIES[4:])
    one, two = [], []
    for h, T in enumerate((100_000, 1_000_000, 3_000_000)):
        lead = "\\midrule\n" if h else ""
        name = {100_000: "10^5", 1_000_000: "10^6", 3_000_000: "3{\\cdot}10^6"}[T]
        head = f"{lead}\\multicolumn{{8}}{{l}}{{\\emph{{$T={name}$}}}}\\\\"
        one.append(head)
        two.append(head)
        last = None
        for j, c in CELLS:
            x, t, name = f"{j}|{c:g}", str(T), NAMES[j] if j != last else ""
            new, last = j != last, j
            p = lambda m: price[f"{x}|{T}|{m}"]
            one.append(" & ".join([name, f"${c:g}$".replace("$0.", "$."), f"{p('best')['ref_cost']:.2f}", f"{p('best')['cost']:.2f}", show(p("U")), show(p("F")), show(p("best")),
                                   show(s["deferred"][f"{j}|{T}|best"]) if new else ""]) + r"\\")
            r = rules[x][t]
            two.append(" & ".join([name, f"${c:g}$".replace("$0.", "$."), show(r["fixed"]["per_best"]), show(r["run_U"]["per_best"]), show(r["start_F"]["per_best"]),
                                   show(guess[x][t]["1"]["per_batch"]), show(proved[x][t]["right"]["per_batch"]),
                                   show(restart[x][t]["thm7"]["per_batch"]) if x in restart else "not run"]) + r"\\")
    return {"cells_price.tex": one, "cells_rules.tex": two}


def figure(s):
    """Coordinates for the two panels: log10 of the ratio against the index of the horizon."""
    price, out = bought(), []
    for tag, get in (("Buy", lambda j, T: price[f"{j}|0.1|{T}|best"]), ("Defer", lambda j, T: s["deferred"][f"{j}|{T}|best"])):
        for j in POOLS:
            v = [get(j, T) for T in LP.T_GRID]
            y = lambda q: round(float(np.log10(q)), 3)
            out.append(f"\\def\\price{tag}{WORD[j]}{{" + " ".join(f"({i},{y(x['ratio'])})" for i, x in enumerate(v)) + "}")
            out.append(f"\\def\\price{tag}{WORD[j]}Ci{{" + ",".join(f"{i}/{y(x['ci'][0])}/{y(x['ci'][1])}" for i, x in enumerate(v)) + "}")
    return "\n".join(out) + "\n"


def macros(s):
    d, price, out = s["deferred"], bought(), {}
    for q, T in zip("ABCD", LP.T_GRID):
        for tag, arm in (("Best", "best"), ("U", "U")):
            v = [d[f"{j}|{T}|{arm}"]["ratio"] for j in POOLS]
            out[f"Dp{tag}{q}Lo"], out[f"Dp{tag}{q}Hi"] = f"{min(v):.1f}", f"{max(v):.1f}"
        low = [(j, c) for j, c in CELLS if price[f"{j}|{c:g}|{T}|best"]["ratio"] < 1]
        out[f"DpBelow{q}"] = str(len(low))
        if any(c != .1 for _, c in low) or any(price[f"{j}|{c:g}|{T}|{m}"]["ratio"] < 1 for j, c in CELLS if c != .1 for m in "UF"):
            raise SystemExit("a ratio below one at c > .1: the text says otherwise")
    if min(x["ci"][0] for x in d.values()) <= 1:
        raise SystemExit("an interval that reaches one: the text says otherwise")
    out["DpUnsafe"] = str(max(x["unsafe"] for x in d.values()))
    return out


def put(path, text):
    """Replaces what stands between the BEGIN and END lines of the figure."""
    old = open(path, encoding="utf-8").read()
    a, b = old.index("% BEGIN data"), old.index("% END data")
    return old[:old.index("\n", a) + 1] + text + old[b:]


def build():
    s = summarise()
    s["macros"] = macros(s)
    files = {os.path.join(LP.RES, "tables", n): "\n".join(rows) + "\n" for n, rows in tables(s).items()}
    files[FIG] = put(FIG, figure(s))
    files[os.path.join(OUT, "summary.json")] = json.dumps(s, indent=1) + "\n"
    return s, files


def main():
    s, files = build()
    if sys.argv[1] == "check":
        bad = [os.path.basename(p) for p, t in files.items() if open(p, encoding="utf-8").read() != t]
        raise SystemExit("differs: " + ", ".join(bad) if bad else print("PASS"))
    for p, t in files.items():
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(t)
    print(json.dumps(s["macros"], indent=0))


if __name__ == "__main__":
    main()
