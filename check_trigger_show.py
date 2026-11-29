"""Analyse tc_trigger output: which factors separate storm-later from no-storm among the
points that reached the convective temperature?"""
import glob
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "trigger_check")
days = {os.path.basename(f)[:-4]: dict(np.load(f)) for f in sorted(glob.glob(os.path.join(S, "t*.npz")))}
FACT = ["dist_bnd", "conv", "mfc", "w700", "rh85_70", "rh70_50", "top_e02", "top_e05", "dcape_e02", "dcape_e05",
        "top_e00", "mlcape", "mllcl", "pbl", "shear", "dist_storm", "td2"]


def auc(x, y):
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    r = rankdata(x)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


print("storm rate (MRMS 40 dBZ within 20 km at t+30..90 min), no storm within 40 km at t")
for k, z in days.items():
    m = z["set"]
    print("  %-6s reached %6d pts: %5.1f%%   capped %6d pts: %5.1f%%" % (
        k, m.sum(), 100 * z["label"][m].mean(), (~m).sum(), 100 * z["label"][~m].mean()))

print("\nAUC among REACHED points (0.5 = useless; >0.5 higher value -> more storms, <0.5 lower value -> more storms)")
print("%-10s " % "factor" + " ".join("%7s" % k for k in days) + "   pooled")
pooled = {f: [] for f in FACT}
for f in FACT:
    vals = []
    for k, z in days.items():
        m = z["set"]
        vals.append(auc(z[f][m].astype(float), z["label"][m].astype(bool)))
    allx = np.concatenate([z[f][z["set"]] for z in days.values()]).astype(float)
    ally = np.concatenate([z["label"][z["set"]] for z in days.values()]).astype(bool)
    print("%-10s " % f + " ".join("%7.2f" % v for v in vals) + "   %6.2f" % auc(allx, ally))

print("\nstorm rate by quartile (pooled, reached points)")
for f in FACT:
    x = np.concatenate([z[f][z["set"]] for z in days.values()]).astype(float)
    y = np.concatenate([z["label"][z["set"]] for z in days.values()]).astype(bool)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    q = np.nanpercentile(x, [25, 50, 75])
    b = np.digitize(x, q)
    print("%-10s edges %8.2f %8.2f %8.2f  rates %s" % (f, *q, "  ".join("%4.1f%%" % (100 * y[b == i].mean()) for i in range(4))))

if len(sys.argv) > 1:
    use = sys.argv[1].split(",")
    print("\nleave-one-day-out logistic regression on", use)

    def prep(z):
        m = z["set"]
        X = np.stack([z[f][m].astype(float) for f in use], 1)
        y = z["label"][m].astype(float)
        ok = np.isfinite(X).all(1)
        return X[ok], y[ok]

    for test in days:
        tr = [prep(z) for k, z in days.items() if k != test]
        Xtr = np.concatenate([a for a, _ in tr])
        ytr = np.concatenate([b for _, b in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        A = np.c_[np.ones(len(Xtr)), (Xtr - mu) / sd]

        def nll(w):
            s = A @ w
            return np.mean(np.logaddexp(0, s) - ytr * s)
        w = minimize(nll, np.zeros(A.shape[1]), method="L-BFGS-B").x
        Xte, yte = prep(days[test])
        s = np.c_[np.ones(len(Xte)), (Xte - mu) / sd] @ w
        print("  test %-6s AUC %.2f   weights %s" % (test, auc(s, yte.astype(bool)),
                                                   " ".join("%s %+.2f" % (f, wi) for f, wi in zip(use, w[1:]))))
