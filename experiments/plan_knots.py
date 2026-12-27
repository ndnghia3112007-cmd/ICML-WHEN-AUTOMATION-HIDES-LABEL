"""The computed policy when the curves of its set bend at other scores than the population does.

  python3 experiments/plan_knots.py distance            # how far each population is from its set
  python3 experiments/plan_knots.py run --procs 27      # raw/
  python3 experiments/plan_knots.py pack | summary | check

The populations are those of link_control.py: a line plus a bump on the easiest 30 percent, so their risk bends at .3. The sets of
plan_policy.py are linear between the multiples of .1, which include .3. Here they are linear between the multiples of .08 or of .125,
which do not, so with a bump every set misses the population by a little. The design and the predictions are in README.md of
results/plan-knots-20261227 (Markdown notes are not part of the archive).
"""
import argparse
import hashlib
import json
import math
import os
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linprog

import link_control as L
import plan_policy as P

OUT = os.path.join(P.HERE, "..", "results", "plan-knots-20261227")
SEED, STREAMS, HORIZONS, K = 2026122731, 100, L.HORIZONS, L.K
FAMS, XI = list(L.FAMILIES), P.SETS
KNOTS = {"8": np.append(np.arange(0, 1, .08), 1.), "125": np.linspace(0, 1, 9)}
CELLS = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (2, 3), (3, 4), (3, 5)]              # bump index of link_control, index in SETS


def program(c, A, b, bounds):
    """plan_policy.program, which stops if the solver ends without a status. Here other settings of the solver are tried first. The
    bound that is returned holds for any multipliers of the right sign, so it does not depend on which attempt gave them."""
    for method, presolve in (("highs", True), ("highs-ds", False), ("highs-ipm", True), ("highs-ipm", False)):
        r = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method=method, options=dict(presolve=presolve))
        if r.status in (0, 2):
            break
        print("solver status", r.status, method, presolve, len(b), flush=True)
    if r.status == 2:
        return None
    assert r.status == 0, r.message
    y = np.maximum(-r.ineqlin.marginals, 0)
    rest, box = c + y @ A, np.array(bounds, float)
    return r.x, y, float(-(y @ b) + np.minimum(rest * box[:, 0], rest * box[:, 1]).sum())


P.program = program


class Curves(P.Curves):
    """The sets of plan_policy.Curves with knots of our choice in place of the multiples of .1."""

    def __init__(self, eps, xi, nodes):
        self.eps, n, V = eps, len(nodes), P.V
        hat = np.stack([np.interp(V, nodes, e) for e in np.eye(n)], 1)
        line, at = np.stack([np.ones(K), V], 1), np.stack([np.ones(n), nodes], 1)
        if xi is None:
            self.Q, N, self.bounds = hat, np.eye(n), [(0, 1)] * n
        else:
            self.Q, N, self.bounds = np.hstack([line, hat]), np.hstack([at, np.eye(n)]), [(-1, 1), (0, 2)] + [(-xi, xi)] * n
        self.p = self.Q.shape[1]
        self.cum = np.concatenate([np.zeros((1, self.p)), np.cumsum(self.Q, 0) / K])
        step = np.diff(N, axis=0)
        rows = [-step, -N[:1], N[-1:], self.cum[[round(P.SAFE_AT * K)]], -self.cum[[K]]]
        rhs = [np.zeros(len(step)), [0], [1], [eps * P.SAFE_AT - P.SLACK], [-eps]]
        if xi is None:
            rows, rhs = rows + [step], rhs + [np.diff(nodes)]                         # slope at most one
        self.A, self.b = np.concatenate(rows), np.concatenate(rhs)


def distance(pop, curves):
    """Largest difference in risk, over the scores, to the closest member of the set."""
    ones, zero = np.ones((K, 1)), np.zeros((len(curves.A), 1))
    A = np.vstack([np.hstack([curves.Q, -ones]), np.hstack([-curves.Q, -ones]), np.hstack([curves.A, zero])])
    r = linprog(np.eye(curves.p + 1)[-1], A_ub=A, b_ub=np.concatenate([pop.r, -pop.r, curves.b]), bounds=curves.bounds + [(0, None)], method="highs")
    return float(r.x[-1])


def distances():
    return {f"{f}{b}|{i}|{q}": round(distance(L.Pop(*L.FAMILIES[f], L.BUMPS[b]), Curves(L.FAMILIES[f][0], XI[i], KNOTS[q])), 6)
            for q in KNOTS for b, i in CELLS for f in FAMS}


def jobs():
    return [(f, b, i, q) for b, i in reversed(CELLS) for q in KNOTS for f in FAMS]


def path(job):
    return os.path.join(OUT, "raw", "-".join(map(str, job)) + ".json")


def work(job):
    f, b, i, q = job
    if not os.path.exists(path(job)):
        rec = P.simulate(L.Pop(*L.FAMILIES[f], L.BUMPS[b]), Curves(L.FAMILIES[f][0], XI[i], KNOTS[q]), STREAMS, HORIZONS,
                         [SEED, FAMS.index(f), b, i, int(q)])
        with open(path(job) + ".tmp", "w") as fh:
            json.dump({str(t): r for t, r in rec.items()}, fh)
        os.replace(path(job) + ".tmp", path(job))
    return job


def run(procs):
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    todo = [j for j in jobs() if not os.path.exists(path(j))]
    with Pool(procs) as p:
        for n, j in enumerate(p.imap_unordered(work, todo), 1):
            print(n, len(todo), *j, flush=True)


def pack():
    a = {}
    for f, b, i, q in jobs():
        r = json.load(open(path((f, b, i, q))))
        for x, kind in (("lost", np.float32), ("paid", np.float32), ("unsafe", bool), ("k", np.int16)):
            a[f"{f}{b}|{i}|{q}|{x}"] = np.array([r[str(t)][x] for t in HORIZONS]).astype(kind)
    np.savez_compressed(os.path.join(OUT, "records.npz"), **a)


def summarise():
    from safety_tables import cp
    a, sha = np.load(os.path.join(OUT, "records.npz")), lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    old = json.load(open(os.path.join(P.OUT, "summary.json"), encoding="utf-8"))["cost"]
    link = json.load(open(os.path.join(P.OUT, "..", "link-control-20261223", "summary.json"), encoding="utf-8"))["cost"]
    cost, unsafe, T = {}, {}, np.array(HORIZONS)
    for f, b, i, q in sorted(jobs()):
        n = f"{f}{b}|{i}|{q}"
        cost[n] = (100 * (a[n + "|lost"] + a[n + "|paid"]).mean(1) / T).tolist()
        unsafe[n] = a[n + "|unsafe"].sum(1).tolist()
    track, change = {}, {}
    for q in KNOTS:
        for f in FAMS:
            for b, i in CELLS:
                change[f"{f}{b}|{i}|{q}"] = [x / y for x, y in zip(cost[f"{f}{b}|{i}|{q}"], old[f"{f}{P.name(b, i)}"])]
                if b == 0 and i < 5:
                    track[f"{f}|{i}|{q}"] = [x / min(y, z) for x, y, z in zip(cost[f"{f}0|{i}|{q}"], link[f"{f}0|link{i}"], link[f"{f}0|ac1"])]
    off = [n for n in unsafe if n[1] != "0"]
    pred = dict(S1=all(cp(x, STREAMS)[0] <= P.DELTA for n in off for x in unsafe[n]),
                S2=all(x[3] <= 1.8 for x in track.values()),
                S3=all(abs(change[n][3] - 1) <= .15 for n in change if n[1] == "0"),
                S4=all(cost[f"{f}0|{i}|{q}"][3] > link[f"{f}0|ac1"][3] for f in FAMS for q in KNOTS for i in (2, 3, 4)))
    return dict(source={"results/plan-knots-20261227/records.npz": sha(os.path.join(OUT, "records.npz"))}, horizons=list(HORIZONS), streams=STREAMS,
                distance=distances(), cost=cost, unsafe=unsafe, over_cheaper_rule=track, over_first_knots=change,
                predictions={k: bool(v) for k, v in pred.items()})


def tables(s, folder):
    num, rows = (lambda x: "none" if x is None else f"${x:g}$".replace("$0.", "$.")), []
    for b, i in CELLS:
        for q in KNOTS:
            keys = [f"{f}{b}|{i}|{q}" for f in FAMS]
            d, c = max(s["distance"][n] for n in keys), [s["over_first_knots"][n][h] for n in keys for h in (1, 2, 3)]
            u = [sum(s["unsafe"][n][h] for n in keys) for h in range(4)]
            last = [s["cost"][n][3] for n in keys]
            rows.append(" & ".join([f"${num(L.BUMPS[b])[1:-1]}$", num(XI[i]), f"$.{'08' if q == '8' else q}$", f"${100 * d:.2f}$",
                                    f"{min(last):.1f} to {max(last):.1f}", f"{min(c):.2f} to {max(c):.2f}", *map(str, u)]) + r"\\")
    with open(os.path.join(folder, "pl_knots.tex"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")


def macros(s):
    off, on = [n for n in s["unsafe"] if n[1] != "0"], [n for n in s["unsafe"] if n[1] == "0"]
    track, change = [x[3] for x in s["over_cheaper_rule"].values()], [s["over_first_knots"][n][3] for n in s["over_first_knots"]]
    return dict(PkHeld=str(sum(s["predictions"].values())), PkPredictions=str(len(s["predictions"])),
                PkOffBad=str(sum(s["unsafe"][n][3] for n in off)), PkOffStreams=f"{STREAMS * len(off):,}".replace(",", "{,}"),
                PkOffMax=str(max(s["unsafe"][n][3] for n in off)), PkOnBad=str(sum(s["unsafe"][n][3] for n in on)),
                PkOnStreams=f"{STREAMS * len(on):,}".replace(",", "{,}"),
                PkTrackLo=f"{min(track):.1f}", PkTrackHi=f"{max(track):.1f}", PkChangeLo=f"{min(change):.2f}", PkChangeHi=f"{max(change):.2f}",
                PkMissHi=f"{math.ceil(1e4 * max(s['distance'][n] for n in off)) / 100:.2f}")


def write(folder, target):
    s = summarise()
    s["macros"] = macros(s)
    tables(s, folder)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(s, fh, indent=1)
    return s


def check():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        write(d, os.path.join(d, "summary.json"))
        same = lambda a, b: open(a, encoding="utf-8").read() == open(b, encoding="utf-8").read()
        ok = same(os.path.join(d, "summary.json"), os.path.join(OUT, "summary.json")) and same(os.path.join(d, "pl_knots.tex"), os.path.join(OUT, "..", "tables", "pl_knots.tex"))
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["distance", "run", "pack", "summary", "check"])
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.what == "distance":
        print(json.dumps(distances(), indent=0))
    elif a.what == "run":
        run(a.procs)
    elif a.what == "pack":
        pack()
    elif a.what == "check":
        raise SystemExit(0 if check() else 1)
    else:
        print(json.dumps(write(os.path.join(OUT, "..", "tables"), os.path.join(OUT, "summary.json"))["macros"], indent=1))
