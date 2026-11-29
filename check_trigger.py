"""Radar check behind frame.tc_trigger (2026-11-29). Which factors turn "convective temperature reached" into actual storms?
For every grid point where the observed temperature has reached the convective temperature
(and no storm within 40 km yet), label = MRMS >= 40 dBZ within ~20 km at t+30/60/90 min.
Factors at time t are saved for analysis (check_trigger_show.py).
python check_trigger.py <tag> <region> <start> <end>   (hourly frames)"""
import datetime as dt
import os
import sys
import time
import warnings

import numpy as np
from scipy import ndimage

warnings.filterwarnings("ignore")
import analysis as an
import data
import frame as fr
import mrms
import run as rn

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "trigger_check")
os.makedirs(S, exist_ok=True)
tag, reg = sys.argv[1], sys.argv[2]
t0, t1 = dt.datetime.fromisoformat(sys.argv[3]), dt.datetime.fromisoformat(sys.argv[4])

LV, CP, G = 2.501e6, an.CP, an.G
EXTRA = {}
_orig_vis = an.visibility


def dilute_top(col, t0_, q0_, eps_km):
    """Height (km AGL) a parcel entraining eps_km per km (moist static energy and total
    water mixed with the environment) stays buoyant up to after it saturates, and its
    dilute CAPE (J/kg). Surface start (t0_, q0_)."""
    p, T, q, z = col["p"], col["t"], col["q"], col["zagl"]
    tv_e = col["tv"]
    hp = CP * t0_ + LV * q0_
    qt = q0_.copy()
    top = np.zeros_like(t0_)
    cape = np.zeros_like(t0_)
    sat_seen = np.zeros(t0_.shape, bool)
    alive = np.ones(t0_.shape, bool)
    Tp = t0_.copy()
    for k in range(1, p.shape[0]):
        dz = np.maximum(z[k] - z[k - 1], 0.0)
        he = 0.5 * (CP * (T[k] + T[k - 1]) + G * (z[k] + z[k - 1]) + LV * (q[k] + q[k - 1]))
        qe = 0.5 * (q[k] + q[k - 1])
        mix = np.minimum(eps_km * dz / 1000.0, 1.0)
        # hp here is moist static energy WITHOUT the g z term: carry it as full MSE instead
        hfull = hp + G * z[k - 1]
        hfull = hfull - mix * (hfull - he)
        qt = qt - mix * (qt - qe)
        hp = hfull - G * z[k]
        # temperature: unsaturated first
        tu = (hp - LV * qt) / CP
        qs = an.qsat(tu, p[k])
        sat = qt > qs
        ts = tu.copy()
        for _ in range(4):                               # Newton: CP T + LV qsat(T) = hp
            qs_t = an.qsat(ts, p[k])
            f = CP * ts + LV * qs_t - hp
            dq = qs_t * LV / (an.RV * ts * ts)
            ts = ts - f / (CP + LV * dq)
        Tp = np.where(sat, ts, tu)
        qv = np.where(sat, an.qsat(Tp, p[k]), qt)
        b = Tp * (1 + 0.608 * qv) - tv_e[k]
        sat_seen |= sat
        dlnp = np.log(np.maximum(p[k - 1], 1e-3) / np.maximum(p[k], 1e-3))
        alive &= ~(sat_seen & (b < 0) & (z[k] > 0))    # first negative after cloud base ends it
        good = alive & sat_seen & (b > 0)
        top = np.where(good, z[k] / 1000.0, top)
        cape += np.where(good, an.RD * b * dlnp, 0.0)
    return top, cape


def _vis(col, hs, u, v, cu, cv, zs):
    out = _orig_vis(col, hs, u, v, cu, cv, zs)
    p, t, q = col["p"], col["t"], col["q"]
    rh = q / np.maximum(an.qsat(t, p), 1e-9)

    def lay(lo, hi):
        m = (p <= lo) & (p >= hi) & (p < p[0:1] - 1)
        return np.where(m, rh, 0).sum(0) / np.maximum(m.sum(0), 1)
    EXTRA["rh85_70"] = lay(850, 700)
    EXTRA["rh70_50"] = lay(700, 500)
    ps, _, q_ml = an.ml_parcel_start(col)
    t_s = col["t"][0]
    q0 = np.minimum(q_ml, an.qsat(t_s, ps))
    for e in (0.0, 0.2, 0.5):
        tp, cp_ = dilute_top(col, t_s, q0, e)
        EXTRA["top_e%02d" % int(e * 10)] = tp
        EXTRA["dcape_e%02d" % int(e * 10)] = cp_
    return out


an.visibility = _vis
fr.tc_chance = lambda *a, **k: {}        # not needed here; saves the 6-run downloads
inp = fr.Inputs(rn.compute_extent([reg]), step=2)
rows = []
t = t0
while t <= t1:
    tt = time.time()
    try:
        d = fr.make_frame(inp, t)
    except Exception as e:
        print(t, "skipped", e)
        t += dt.timedelta(hours=1)
        continue
    d.update(EXTRA)
    g = inp.grid
    dxk = g.dx / 1000.0
    run = d["_run"]
    fh = int((fr.floor_hour(t) - run).total_seconds() // 3600)
    try:
        vv, _ = data.load(data.hrrr_url(run, fh, "prs"), [("VVEL", "700 mb")])
        w700 = ndimage.gaussian_filter(g.take(vv[("VVEL", "700 mb")]), 2.0)   # Pa/s, negative = up
    except Exception as e:
        print("  no VVEL:", e)
        w700 = np.full(g.shape, np.nan)
    # radar now and later
    r0 = d.get("refl")
    if r0 is None:
        print(t, "no radar")
        t += dt.timedelta(hours=1)
        continue
    r0 = np.nan_to_num(r0, nan=0)
    later = np.zeros(g.shape)
    for m in (30, 60, 90):
        got = mrms.reflectivity(t + dt.timedelta(minutes=m), g)
        if got is not None:
            later = np.maximum(later, np.nan_to_num(got[0], nan=0))
    near = lambda a, km: ndimage.maximum_filter(a, size=int(round(2 * km / dxk)) | 1)
    storm_now40 = near((r0 >= 40).astype(float), 40) > 0
    dist_storm = ndimage.distance_transform_edt(r0 < 40) * dxk
    label = near((later >= 40).astype(float), 20) > 0
    # lift
    us = ndimage.gaussian_filter(d["u10"], 15 / dxk)
    vs = ndimage.gaussian_filter(d["v10"], 15 / dxk)
    conv = -(np.gradient(us, g.dx, axis=1) + np.gradient(vs, g.dx, axis=0)) * 1e5
    bnd = d.get("bnd_obs_dens", np.zeros(g.shape, bool)) | d.get("bnd_obs_moist", np.zeros(g.shape, bool))
    dist_bnd = ndimage.distance_transform_edt(~bnd) * dxk if bnd.any() else np.full(g.shape, 999.0)
    _, hs, _, _ = inp.hrrr_at(t)
    diff = (d["t2"] - d["tconv"]) * 1.8
    box = rn.render.region_mask(g, reg) if hasattr(rn, "render") else None
    import render
    box = render.region_mask(g, reg)
    reached = box & np.isfinite(diff) & (diff >= -1.0) & ~storm_now40 & inp.land(run)
    capped = box & np.isfinite(diff) & (diff < -1.0) & ~storm_now40 & inp.land(run)
    f = {"conv": conv, "mfc": d["mfc"], "dist_bnd": dist_bnd, "w700": w700, "pbl": hs["pbl"],
         "rh85_70": d["rh85_70"], "rh70_50": d["rh70_50"], "mlcape": d["mlcape"], "mllcl": d["mllcl"],
         "shear": d["bwd6"] * 1.944, "dist_storm": dist_storm, "td2": (d["td2"] - 273.15) * 1.8 + 32,
         "diff": diff}
    for k in EXTRA:
        if k.startswith(("top_", "dcape_")):
            f[k] = d[k]
    for name, m in (("reached", reached), ("capped", capped)):
        idx = np.nonzero(m)
        row = {"time": np.full(len(idx[0]), t.hour), "label": label[idx], "set": np.full(len(idx[0]), name == "reached")}
        for k, a in f.items():
            row[k] = np.asarray(a)[idx]
        rows.append(row)
    print("%s  reached %5d (storms later %4.1f%%)  capped %5d (storms later %4.1f%%)  %.0f s" % (
        t.strftime("%m-%d %HZ"), reached.sum(), 100 * label[reached].mean() if reached.any() else 0,
        capped.sum(), 100 * label[capped].mean() if capped.any() else 0, time.time() - tt), flush=True)
    t += dt.timedelta(hours=1)

out = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
np.savez(os.path.join(S, "%s.npz" % tag), **out)
print("saved", len(out["label"]))
