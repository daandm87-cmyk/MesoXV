"""Load the inputs for one 15-minute frame and run the analysis."""
from __future__ import annotations

import datetime as dt

import numpy as np
from scipy.ndimage import gaussian_filter

import data
import grids
import analysis as an
import boundaries as bnd
import mrms
import vad

PRS_LEVELS = [1000, 975, 950, 925, 900, 875, 850, 800, 750, 700, 650, 600, 550, 500,
              450, 400, 350, 300, 250, 200, 150, 100]
WIND_TOP_HPA = 300           # winds above this aren't needed (0-6 km AGL)

HRRR_SFC = [("PRES", "surface"), ("HGT", "surface"), ("TMP", "2 m above ground"),
            ("SPFH", "2 m above ground"), ("UGRD", "10 m above ground"),
            ("VGRD", "10 m above ground"), ("HPBL", "surface")]
HRRR_CHECK = [("CAPE", "surface"), ("CIN", "surface"), ("CAPE", "90-0 mb above ground"),
              ("CIN", "90-0 mb above ground"), ("CAPE", "255-0 mb above ground"),
              ("HLCY", "1000-0 m above ground"), ("HLCY", "3000-0 m above ground")]
RTMA = [("PRES", "surface"), ("HGT", "surface"), ("TMP", "2 m above ground"),
        ("DPT", "2 m above ground"), ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground")]

RTMA_DELAY = dt.timedelta(minutes=18)    # RTMA-RU lands ~15-18 min after valid time
HRRR_DELAY = dt.timedelta(minutes=55)    # an HRRR run's first hours are up ~50-55 min after init

# Observed vs forecast. Baseline = the newest 00/06/12/18Z run (the run a chase day is
# planned on); "newest" = the run the frame uses. When the newest run IS the baseline (the
# first hour after a 00/06/12/18Z run comes in), the outlines use the run an hour older,
# so both layers are always there.
HRRR_TQ = [("TMP", "2 m above ground"), ("DPT", "2 m above ground"), ("SPFH", "2 m above ground")]
BASE_EVERY_H = 6
LAPSE_T = 0.0065       # K/m: RTMA's 2 m temperature moved to HRRR's terrain height
LAPSE_TD = 0.0018      # K/m: same for dewpoint
DEP_SMOOTH = 1.0       # grid cells (6 km): takes the station-sized speckle out of RTMA - HRRR


def forecast_runs(newest):
    """(baseline run, newest-run outlines) for a frame whose analysis uses `newest`."""
    base = newest - dt.timedelta(hours=newest.hour % BASE_EVERY_H)
    return base, (newest if newest != base else newest - dt.timedelta(hours=1))


def floor_hour(t):
    return t.replace(minute=0, second=0, microsecond=0)


def hrrr_run_for(valid):
    """The newest HRRR run you'd actually have when this frame's RTMA arrives."""
    return floor_hour(valid + RTMA_DELAY - HRRR_DELAY)


def prs_wanted():
    w = []
    for p in PRS_LEVELS:
        lev = "%d mb" % p
        w += [("TMP", lev), ("SPFH", lev), ("HGT", lev)]
        if p >= WIND_TOP_HPA:
            w += [("UGRD", lev), ("VGRD", lev)]
    return w


class Inputs:
    """Caches HRRR hours (already cut to the analysis grid) between frames."""

    def __init__(self, extent, step=2, check=False):
        self.extent, self.step, self.check = extent, step, check
        self.grid = None
        self._hrrr = {}
        self._rtma_remap = None
        self._rtma_grid = None
        self._rtma_zs = None
        self._tq = {}
        self._t2 = {}

    def land(self, run):
        """HRRR land mask (bool) on the analysis grid; static, so loaded once."""
        if getattr(self, "_land", None) is None:
            f, hgrid = data.load(data.hrrr_url(run, 1, "sfc"), [("LAND", "surface")])
            self._ensure_grid(hgrid)
            self._land = self.grid.take(f[("LAND", "surface")]) >= 0.5
        return self._land

    def hrrr_t2(self, run, valid):
        """Run `run`'s 2 m temperature (K) at exactly `valid` (15-minute output between
        whole hours). Only TMP: the convective-temperature chance needs it for 6 runs."""
        mins = int(round((valid - run).total_seconds() / 60.0))
        key = (run, mins)
        if key not in self._t2:
            w = [HRRR_TQ[0]]
            if mins % 60 == 0:
                f, hgrid = data.load(data.hrrr_url(run, mins // 60, "sfc"), w)
            else:
                f, hgrid = data.load(data.hrrr_url(run, mins // 60 + 1, "subh"), w, step="%d min fcst" % mins)
            self._ensure_grid(hgrid)
            self._t2[key] = self.grid.take(f[w[0]])
            if len(self._t2) > 160:
                self._t2.pop(next(iter(self._t2)))
        return self._t2[key]

    def hrrr_tq_at(self, run, valid):
        """Run `run`'s 2 m temperature, dewpoint (K) and specific humidity at exactly `valid`:
        HRRR's 15-minute output (wrfsubhf) between whole hours, the hourly file on them.
        Exact times matter for boundaries: blending two hours smears a moving front into
        two half-strength ones. Returns (fields incl. "land", forecast hour)."""
        mins = int(round((valid - run).total_seconds() / 60.0))
        key = (run, mins)
        if key not in self._tq:
            if mins % 60 == 0:
                f, hgrid = data.load(data.hrrr_url(run, mins // 60, "sfc"), HRRR_TQ)
            else:
                f, hgrid = data.load(data.hrrr_url(run, mins // 60 + 1, "subh"), HRRR_TQ,
                                     step="%d min fcst" % mins)
            self._ensure_grid(hgrid)
            g = self.grid
            self._tq[key] = {"t": g.take(f[HRRR_TQ[0]]), "td": g.take(f[HRRR_TQ[1]]),
                             "q": g.take(f[HRRR_TQ[2]]), "land": self.land(run)}
            if len(self._tq) > 12:
                self._tq.pop(next(iter(self._tq)))
        return self._tq[key], mins / 60.0

    def _ensure_grid(self, hgrid):
        if self.grid is None:
            self.grid = grids.AnalysisGrid(hgrid, self.extent, self.step)

    def hrrr(self, run, fxx):
        key = (run, fxx)
        if key in self._hrrr:
            return self._hrrr[key]
        sfc_w = HRRR_SFC + (HRRR_CHECK if self.check else [])
        sf, hgrid = data.load(data.hrrr_url(run, fxx, "sfc"), sfc_w)
        self._ensure_grid(hgrid)
        g = self.grid
        pr, _ = data.load(data.hrrr_url(run, fxx, "prs"), prs_wanted())
        nl = len(PRS_LEVELS)
        prof = {k: np.full((nl,) + g.shape, np.nan, np.float32) for k in ("t", "q", "z", "u", "v")}
        for i, p in enumerate(PRS_LEVELS):
            lev = "%d mb" % p
            prof["t"][i] = g.take(pr[("TMP", lev)])
            prof["q"][i] = g.take(pr[("SPFH", lev)])
            prof["z"][i] = g.take(pr[("HGT", lev)])
            if p >= WIND_TOP_HPA:
                prof["u"][i] = g.take(pr[("UGRD", lev)])
                prof["v"][i] = g.take(pr[("VGRD", lev)])
            else:                                   # not used below 6 km AGL; keep finite
                prof["u"][i] = prof["u"][i - 1]
                prof["v"][i] = prof["v"][i - 1]
        prof["p"] = np.broadcast_to(np.array(PRS_LEVELS, np.float32)[:, None, None],
                                    prof["t"].shape).copy()
        sfc = {"p": g.take(sf[("PRES", "surface")]) / 100.0,
               "zs": g.take(sf[("HGT", "surface")]),
               "t": g.take(sf[("TMP", "2 m above ground")]),
               "q": g.take(sf[("SPFH", "2 m above ground")]),
               "u": g.take(sf[("UGRD", "10 m above ground")]),
               "v": g.take(sf[("VGRD", "10 m above ground")]),
               "pbl": g.take(sf[("HPBL", "surface")])}
        check = {("%s %s" % w): g.take(sf[w]) for w in HRRR_CHECK} if self.check else {}
        self._hrrr[key] = (sfc, prof, check)
        if len(self._hrrr) > 10:          # newest run's two hours + the forecast-check runs'
            self._hrrr.pop(next(iter(self._hrrr)))
        return self._hrrr[key]

    def hrrr_at(self, valid, run=None):
        """HRRR surface + profile at `valid`, linear in time between two hours.
        With `run`: that run only (no falling back to an older one)."""
        h0 = floor_hour(valid)
        a = valid.minute / 60.0
        fixed = run is not None
        run = run or hrrr_run_for(valid)
        for attempt in range(3):          # newest run not fully posted yet: use the one before
            f0 = int((h0 - run).total_seconds() // 3600)
            try:
                s0, p0, c0 = self.hrrr(run, f0)
                if a == 0:
                    return run, s0, p0, c0
                s1, p1, c1 = self.hrrr(run, f0 + 1)
                break
            except data.Missing:
                if fixed or attempt == 2:
                    raise
                run -= dt.timedelta(hours=1)
        mix = lambda x, y: (1 - a) * x + a * y
        sfc = {k: mix(s0[k], s1[k]) for k in s0}
        prof = {k: mix(p0[k], p1[k]) for k in p0}
        check = {k: mix(c0[k], c1[k]) for k in c0}
        return run, sfc, prof, check

    def rtma(self, valid):
        f, rgrid = data.load(data.rtma_url(valid), RTMA)
        g = self.grid
        if self._rtma_remap is None:
            self._rtma_remap = g.remapper(rgrid)
            self._rtma_grid = rgrid
        r = self._rtma_remap
        out = {"p": r(f[("PRES", "surface")]) / 100.0, "zs": r(f[("HGT", "surface")]),
               "t": r(f[("TMP", "2 m above ground")]), "td": r(f[("DPT", "2 m above ground")])}
        ue, ve = grids.grid_to_earth(f[("UGRD", "10 m above ground")], f[("VGRD", "10 m above ground")],
                                     rgrid, self._rtma_lon(rgrid))
        ue, ve = r(ue), r(ve)
        out["u"], out["v"] = grids.earth_to_grid(ue, ve, g.hgrid, g.lon)
        return out

    def _rtma_lon(self, rgrid):
        if getattr(self, "_rlon", None) is None:
            p = grids.proj_of(rgrid)
            x0, y0 = grids.origin_xy(rgrid)
            xs = x0 + np.arange(rgrid["nx"]) * rgrid["DxInMetres"]
            ys = y0 + np.arange(rgrid["ny"]) * rgrid["DyInMetres"]
            X, Y = np.meshgrid(xs, ys)
            self._rlon, _ = p(X, Y, inverse=True)
        return self._rlon


def make_frame(inp: Inputs, valid: dt.datetime, model_only=False):
    """Analysis for one valid time. model_only=True uses HRRR's own surface
    (for checking the parcel/wind code against HRRR's own CAPE and SRH)."""
    run, hs, prof, check = inp.hrrr_at(valid)
    g = inp.grid
    if model_only:
        s = dict(hs)
    else:
        r = inp.rtma(valid)
        # RTMA pressure is at RTMA's terrain height; move it to HRRR's (hydrostatic)
        tv = r["t"] * (1 + 0.608 * an.q_from_td(r["td"], r["p"]))
        p_adj = r["p"] * np.exp(-G_OVER_RD * (hs["zs"] - r["zs"]) / tv)
        s = {"p": p_adj, "t": r["t"], "q": an.q_from_td(np.minimum(r["td"], r["t"]), p_adj),
             "u": r["u"], "v": r["v"], "zs": hs["zs"], "pbl": hs["pbl"]}
        for k in ("p", "t", "q", "u", "v"):                      # RTMA gaps (offshore): use HRRR
            bad = ~np.isfinite(s[k])
            if bad.any():
                s[k] = np.where(bad, hs[k], s[k])
    s["t_model"], s["q_model"], s["p_model"] = hs["t"], hs["q"], hs["p"]
    s["zs"], s["pbl"] = hs["zs"], hs["pbl"]
    out = an.analyse(s, prof, g.dx)
    out["_run"] = run
    out["_check"] = check
    if not model_only:
        # radar context and observed low-level shear: never let these stop a frame
        try:
            got = mrms.reflectivity(valid, g)
            if got is not None:
                out["refl"], out["_refl_time"] = got
        except Exception as e:
            print("   radar reflectivity unavailable: %s" % e, flush=True)
        try:
            out["_vad"] = vad.observe(valid, g, out)
        except Exception as e:
            print("   radar wind profiles unavailable: %s" % e, flush=True)
            out["_vad"] = []
        try:
            out.update(departures(inp, valid, run, r, hs["zs"]))
        except Exception as e:
            print("   forecast check unavailable: %s" % e, flush=True)
        try:
            out.update(cap_departures(inp, valid, run, hs, prof, out))
        except Exception as e:
            print("   cap forecast check unavailable: %s" % e, flush=True)
        try:
            out.update(boundary_positions(inp, valid, run, r, hs))
        except Exception as e:
            print("   boundary check unavailable: %s" % e, flush=True)
        try:
            out.update(tc_chance(inp, valid, run, r, hs, out["tconv"]))
        except Exception as e:
            print("   convective-temperature chance unavailable: %s" % e, flush=True)
        try:
            out["tc_trig"] = tc_trigger(out, inp.grid.dx)
        except Exception as e:
            print("   storm trigger unavailable: %s" % e, flush=True)
        try:
            out.update(low_cape(out, inp.grid.dx))
        except Exception as e:
            print("   low-CAPE map unavailable: %s" % e, flush=True)
    return out


# Low-CAPE tornado setup (cool-season, high shear). Tested 2026-12-23 on Nov-Mar days
# 2019-2025 in the Ohio Valley: STP still ranks these days, but winter tornadoes happen
# far below the usual cut-offs. Levels: 1 = STP LC_STP[0]+ nearby; 2 = STP LC_STP[1]+ and a
# 40 dBZ storm nearby; 3 = STP LC_STP[2]+ and a storm. "Nearby" = 40 km. Same as HRRR Trends.
# The levels held in every CAPE range on those winter days, so they are drawn above
# LC_CAPE[1] too; lc_more marks that part, and a region that is mostly lc_more (spring) is
# skipped in favour of the STP map (render.worth_showing).
LC_CAPE = (25.0, 1000.0)    # J/kg, highest SBCAPE within LC_NEAR_KM: some at all, low-CAPE limit
LC_SHEAR_MS = 18.0          # 0-6 km shear, 35 kt
LC_STP = (0.2, 0.5, 1.0)    # low, medium, high
LC_STORM_DBZ = 40.0
LC_NEAR_KM = 40.0


def low_cape(d, dx_m):
    """lowcape: 0 = no setup, 1/2/3 = low/medium/high. lc_more: 1 where that has CAPE over the limit."""
    from scipy.ndimage import maximum_filter
    r = int(round(LC_NEAR_KM * 1000.0 / dx_m))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    circle = yy ** 2 + xx ** 2 <= (r + 0.3) ** 2
    near = lambda a: maximum_filter(np.nan_to_num(a, nan=0.0), footprint=circle)
    cape, stp = near(d["sbcape"]), near(d["stp"])
    storm = near(d["refl"]) >= LC_STORM_DBZ if d.get("refl") is not None else np.zeros(stp.shape, bool)
    sheared = np.nan_to_num(d["bwd6"], nan=0.0) >= LC_SHEAR_MS
    setup = sheared & (cape >= LC_CAPE[0]) & (stp >= LC_STP[0])
    level = setup.astype(np.float32)
    level[setup & storm & (stp >= LC_STP[1])] = 2.0
    level[setup & storm & (stp >= LC_STP[2])] = 3.0
    return {"lowcape": level.astype(np.float32), "lc_more": (setup & (cape > LC_CAPE[1])).astype(np.float32)}


# Where the convective temperature is reached, how likely is a NEW storm (MRMS 40 dBZ within
# ~20 km in the next 30-90 min)? Logistic model fitted 2026-11-29 on 5 days (2026-04-17,
# 04-29, 06-11, 06-21, 2025-07-10; ~400,000 reached points without a storm within 40 km).
# Held out by day: predicted 0-5 % -> 4 % observed, 30 %+ -> 32 %; mean AUC 0.74. Mid-level
# and low-level humidity (entrainment: dry air aloft kills thermals) matter most, then
# surface convergence and a boundary nearby. HRRR 700 mb vertical motion added nothing.
TRIG_W = {"b": -5.2098, "rh70_50": 2.6933, "rh85_70": 3.3726, "conv15": 0.0757, "dist_bnd": -0.00376}
TRIG_CONV_CLIP = 6.0        # 1e-5 s-1, as in the fit
TRIG_DIST_CAP_KM = 300.0
TRIG_CLASSES = (0.08, 0.20)  # < 8 %: cumulus likely, 8-20 %: storms possible, >= 20 %: storms favoured


def tc_trigger(d, dx_m):
    """Chance (0-1) of a new storm within ~90 min where the convective temperature is
    reached (NaN elsewhere)."""
    from scipy.ndimage import distance_transform_edt
    bnd = d.get("bnd_obs_dens")
    if bnd is not None:
        bnd = bnd | d["bnd_obs_moist"]
    dist = (distance_transform_edt(~bnd) * dx_m / 1000.0 if bnd is not None and bnd.any()
            else np.full(d["t2"].shape, TRIG_DIST_CAP_KM))
    s = (TRIG_W["b"] + TRIG_W["rh70_50"] * d["rh70_50"] + TRIG_W["rh85_70"] * d["rh85_70"]
         + TRIG_W["conv15"] * np.clip(d["conv15"], -TRIG_CONV_CLIP, TRIG_CONV_CLIP)
         + TRIG_W["dist_bnd"] * np.minimum(dist, TRIG_DIST_CAP_KM))
    p = 1.0 / (1.0 + np.exp(-s))
    reached = np.isfinite(d["tconv"]) & ((d["t2"] - d["tconv"]) * 1.8 >= -1.0)
    return np.where(reached, p, np.nan).astype(np.float32)


# Chance to reach the convective temperature: a time-lagged ensemble of the last TC_RUNS
# HRRR runs. Each run's remaining warming today is added to the OBSERVED temperature now
# (its current error fades out with an e-folding time), and the share of runs whose
# afternoon maximum reaches the convective temperature is the chance. The convective
# temperature itself stays as it is now (the profile aloft isn't re-forecast).
TC_RUNS = 6
TC_MIN_RUNS = 3
TC_DAY_END_UTC = 1          # the heating day ends 01Z (8 PM CDT / 7 PM CST)
TC_BIAS_EFOLD_H = 3.0       # an observed-vs-forecast difference now fades over ~3 h


def heating_hours(valid):
    """Whole hours left in today's heating day after `valid`; [] at night (01Z-12Z)."""
    if TC_DAY_END_UTC <= valid.hour < 12:
        return []
    end = floor_hour(valid).replace(hour=TC_DAY_END_UTC)
    if valid.hour >= 12:
        end += dt.timedelta(days=1)
    out, h = [], floor_hour(valid) + dt.timedelta(hours=1)
    while h <= end:
        out.append(h)
        h += dt.timedelta(hours=1)
    return out


def tc_chance(inp, valid, newest, r, hs, tconv):
    hours = heating_hours(valid)
    if not hours or not np.isfinite(tconv).any():
        return {}
    dz = hs["zs"] - r["zs"]                     # work on HRRR's terrain, like departures()
    t_obs = r["t"] - LAPSE_T * dz
    tc = tconv - LAPSE_T * dz
    votes, n = np.zeros_like(t_obs), 0
    for k in range(TC_RUNS):
        run = newest - dt.timedelta(hours=k)
        fmax = 48 if run.hour % 6 == 0 else 18
        try:
            now = inp.hrrr_t2(run, valid)
            best = t_obs.copy()
            for h in hours:
                fh = int((h - run).total_seconds() // 3600)
                if fh > fmax:
                    break
                w = np.exp(-(h - valid).total_seconds() / 3600.0 / TC_BIAS_EFOLD_H)
                best = np.fmax(best, inp.hrrr_t2(run, h) + (t_obs - now) * w)
        except data.Missing as e:
            print("   HRRR %sZ skipped for the convective-temperature chance: %s" % (run.strftime("%H"), e), flush=True)
            continue
        votes += best >= tc
        n += 1
    if n < TC_MIN_RUNS:
        return {}
    p = np.where(t_obs >= tc, 1.0, votes / n)
    p = _smooth(np.where(np.isfinite(tc), p, np.nan), DEP_SMOOTH) * 100.0
    return {"tc_prob": p, "_tc_runs": n, "_tc_end": hours[-1]}


def boundary_positions(inp, valid, newest, r, hs):
    """Fronts/outflow (density) and dryline/moisture boundaries, found the same way in the
    observed surface and in the baseline and newest HRRR runs at exactly `valid`.
    Keys bnd_<obs|base|new>_<dens|moist> (bool), plus the observed contrast *_g."""
    zs = hs["zs"]
    dz = zs - r["zs"]
    t_obs = r["t"] - LAPSE_T * dz
    td_obs = np.minimum(r["td"] - LAPSE_TD * dz, t_obs)
    q_obs = an.q_from_td(td_obs, hs["p"])
    land, dx = inp.land(newest), inp.grid.dx
    out = {}
    got = bnd.find(t_obs, td_obs, q_obs, zs, land, dx)
    out.update({"bnd_obs_dens": got["dens"], "bnd_obs_moist": got["moist"],
                "bnd_obs_dens_g": got["dens_g"], "bnd_obs_moist_g": got["moist_g"]})
    for tag, run in zip(("base", "new"), forecast_runs(newest)):
        try:
            f, _ = inp.hrrr_tq_at(run, valid)
        except data.Missing as e:
            print("   %s run for the boundary check unavailable: %s" % (tag, e), flush=True)
            continue
        got = bnd.find(f["t"], f["td"], f["q"], zs, land, dx)
        out["bnd_%s_dens" % tag], out["bnd_%s_moist" % tag] = got["dens"], got["moist"]
    return out


CIN_FLOOR = -300.0       # J/kg: "capped, period". No LFC at all counts as this too.
CAP_CAPE_MIN = 250.0     # cap check only where the observed OR the forecast air has MLCAPE 250+


def cap_departures(inp, valid, newest, hs, prof, obs):
    """Observed minus forecast MLCIN (J/kg; + = cap weaker than forecast). Observed = this
    frame's analysis (RTMA surface + newest HRRR aloft); forecast = the same parcel code on
    each run's own surface and profile at `valid`. dcin_base / dcin_new like departures()."""
    cin_o = np.maximum(np.nan_to_num(obs["mlcin"], nan=CIN_FLOOR), CIN_FLOOR)
    land = inp.land(newest)
    out = {}
    for tag, run in zip(("base", "new"), forecast_runs(newest)):
        try:
            if run == newest:
                s, p = hs, prof
            else:
                _, s, p, _ = inp.hrrr_at(valid, run)
        except data.Missing as e:
            print("   %s run for the cap check unavailable: %s" % (tag, e), flush=True)
            continue
        s = dict(s)
        s["t_model"], s["q_model"], s["p_model"] = s["t"], s["q"], s["p"]
        cape_f, cin_f = an.ml_cape_cin(s, p)
        cin_f = np.maximum(np.nan_to_num(cin_f, nan=CIN_FLOOR), CIN_FLOOR)
        matter = land & ((obs["mlcape"] >= CAP_CAPE_MIN) | (cape_f >= CAP_CAPE_MIN))
        out["dcin_" + tag] = _smooth(np.where(matter, cin_o - cin_f, np.nan), DEP_SMOOTH)
    return out


def _smooth(a, sigma):
    """Gaussian smoothing that leaves gaps (offshore, no RTMA) as gaps."""
    ok = np.isfinite(a)
    num = gaussian_filter(np.where(ok, a, 0.0), sigma)
    den = gaussian_filter(ok.astype(np.float32), sigma)
    return np.where(ok & (den > 0.2), num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def departures(inp, valid, newest, r, zs_model):
    """Observed (RTMA) minus forecast 2 m temperature and dewpoint, F, against the baseline
    (newest 00/06/12/18Z) run -> dt_base/dtd_base and the newest run -> dt_new/dtd_new.
    A run that isn't posted just leaves its fields out (the maps say so)."""
    dz = zs_model - r["zs"]
    t_obs = r["t"] - LAPSE_T * dz
    td_obs = np.minimum(r["td"] - LAPSE_TD * dz, t_obs)
    out = {}
    for tag, run in zip(("base", "new"), forecast_runs(newest)):
        try:
            f, fh = inp.hrrr_tq_at(run, valid)
        except data.Missing as e:
            print("   %s run for the forecast check unavailable: %s" % (tag, e), flush=True)
            continue
        # land only: over the Great Lakes and the Gulf both sides are mostly model, and
        # RTMA - HRRR there was a lake-sized +6F blob on the first test (2026-06-11)
        land = f["land"]
        out["dt_" + tag] = _smooth(np.where(land, (t_obs - f["t"]) * 1.8, np.nan), DEP_SMOOTH)
        out["dtd_" + tag] = _smooth(np.where(land, (td_obs - f["td"]) * 1.8, np.nan), DEP_SMOOTH)
        out["_%s_run" % tag] = run
        out["_%s_fh" % tag] = (valid - run).total_seconds() / 3600.0
    return out


G_OVER_RD = an.G / an.RD
