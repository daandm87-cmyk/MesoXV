"""MesoXV maps: one PNG per product, region and frame.

US chasing units like SPC's pages: F, knots, J/kg, m2/s2, mb.
Palettes are colour-vision-deficiency safe: every one here is single-hue sequential
or purple-orange diverging, and CIN is shown with blue hatching, never with
a green/red contrast.
"""
from __future__ import annotations

import io

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from shapely.geometry import box
import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter

HRRR_CRS = ccrs.LambertConformal(
    central_longitude=-97.5, central_latitude=38.5, standard_parallels=(38.5, 38.5),
    globe=ccrs.Globe(ellipse="sphere", semimajor_axis=6371229, semiminor_axis=6371229))
PC = ccrs.PlateCarree()

plt.rcParams["hatch.color"] = "#0072B2"
plt.rcParams["hatch.linewidth"] = 0.6

KT = 1.943844
BLUE = "#0072B2"       # Okabe-Ito
PURPLE = "#8E4FA0"
INK = "#1d2a35"

REGIONS = {
    "plains":     ("Plains", [-106.0, -86.0, 29.0, 47.0]),
    "midwest":    ("Midwest", [-100.0, -84.0, 37.0, 46.5]),
    "iowa":       ("Iowa", [-98.0, -89.0, 39.8, 44.6]),
    "s_plains":   ("Southern Plains", [-104.5, -92.0, 29.5, 38.5]),
    "c_plains":   ("Central Plains", [-104.5, -92.5, 35.5, 43.5]),
    "n_plains":   ("Northern Plains", [-105.0, -93.0, 41.0, 49.0]),
    "ohio_valley": ("Ohio Valley", [-93.0, -80.5, 35.0, 42.0]),
    "southeast":  ("Southeast", [-95.0, -79.0, 29.0, 37.5]),
}


def f_of(k):
    return (k - 273.15) * 9 / 5 + 32


# ------------------------------------------------------------------ products
# Each product: title, units, fill (field fn, levels, cmap, extend), overlays.
def _cin_hatch(key):
    return ("cin", key)


RADAR = ("radar",)        # MRMS composite reflectivity outlines, 35 and 50 dBZ

# Tornado Visibility's storm-mode colours (C:\Tornado_Visibility\chase_beauty.py): purple/blue HP,
# a flat teal Classic block, yellow-green to yellow LP. No red/green opposition.
from matplotlib.colors import LinearSegmentedColormap
TV_CMAP = LinearSegmentedColormap.from_list("hp_classic_lp", [
    (0.00, "#3b0a4a"), (0.40, "#3a72b8"), (0.4001, "#1fb89a"), (0.60, "#1fb89a"),
    (0.6001, "#a8d63a"), (1.00, "#fce91a")])
TV_LEVELS = [round(x, 2) for x in np.arange(0, 1.0001, 0.05)]


# Observed vs forecast (frame.departures): shaded = RTMA minus the baseline 00/06/12/18Z HRRR
# run, outlines = minus the newest run, thicker for bigger differences. Orange = more
# moisture / more heating than forecast, purple = less.
DEP_LEVELS = [-10, -8, -6, -4, -2, 2, 4, 6, 8, 10]
# outlines start at 4F: +-2F against a 1-2 h old run was mostly noise and spaghetti
DEP_LINES = [(-8, 2.8), (-6, 2.0), (-4, 1.2), (4, 1.2), (6, 2.0), (8, 2.8)]
DEP_POS, DEP_NEG = "#b35806", "#542788"          # the ends of PuOr


def _runs_text(d):
    b, n = d.get("_base_run"), d.get("_new_run")
    if b is None:
        return ""
    s = "shaded: minus HRRR %sZ (baseline, %.0f h fcst)" % (b.strftime("%H"), d["_base_fh"])
    if n is not None:
        s += "  ·  outlines: minus HRRR %sZ (%.0f h), thicker = bigger" % (n.strftime("%H"), d["_new_fh"])
    return s


CAP_LEVELS = [-150, -100, -50, -25, 25, 50, 100, 150]
CAP_LINES = [(-150, 2.8), (-100, 2.0), (-50, 1.2), (50, 1.2), (100, 2.0), (150, 2.8)]


def _dep(key, title, units, more, levels=DEP_LEVELS, lines=DEP_LINES, thr=2.0, why=None):
    def show(d):
        a = np.abs(d[key + "_base"])
        return np.fmax(a, np.abs(d[key + "_new"])) if key + "_new" in d else a
    return dict(title=title,
                units=lambda d: "%s  ·  orange = %s than forecast\n%s" % (units, more, _runs_text(d)),
                fill=(lambda d: d.get(key + "_base"), levels, "PuOr_r", "both"),
                over=[("dep_lines", key + "_new", lines), RADAR], needs=key + "_base",
                needs_why="The baseline HRRR run for this time isn't available.",
                show=(show, thr, why or "observed values are within %g of both HRRR runs" % thr))


# Convective temperature: a parcel can't start colder than the air it sits in, so "how far
# above" isn't measurable. Purples = degrees still to go; reached (within 1F) is split by the
# storm trigger (frame.tc_trigger) into three oranges, coded 10 / 20 / 30 by _tc_fill.
TC_LEVELS = [-16, -12, -9, -6, -4, -2, -1, 15, 25, 35]
TC_CMAP = matplotlib.colors.ListedColormap(["#3f007d", "#54278f", "#6a51a3", "#807dba", "#9e9ac8",
                                            "#bcbddc", "#dadaeb", "#FBE3B5", "#F0A33A", "#B35806"])
# Low-CAPE tornado setup (frame.low_cape): one purple, darker = higher level
LC_CMAP = matplotlib.colors.ListedColormap(["#d3c6e6", "#9474bd", "#3f1f6b"])
LC_TICKS = ([1, 2, 3], ["Low: STP 0.2+, no storm yet", "Medium: STP 0.2-1 and a storm", "High: STP 1+ and a storm"])
TC_TICKS = ([-16, -12, -9, -6, -4, -2, -1, 7, 20, 30],
            ["-16", "-12", "-9", "-6", "-4", "-2", "-1", "cumulus\nlikely", "storms\npossible", "storms\nfavoured"])


def _tc_fill(d):
    diff = (d["t2"] - d["tconv"]) * 1.8
    trig = d.get("tc_trig")
    if trig is None:                                  # no trigger: reached, unclassified
        return np.where(diff >= -1.0, 20.0, diff)
    lo, hi = 0.08, 0.20                               # frame.TRIG_CLASSES
    cls = np.where(trig >= hi, 30.0, np.where(trig >= lo, 20.0, 10.0))
    return np.where(np.isfinite(trig), cls, np.where(diff >= -1.0, 20.0, diff))

BND_OBS, BND_BASE, BND_NEW = "#111111", "#E69F00", "#0072B2"     # black / Okabe-Ito orange / blue


def _bnd_runs(d):
    b, n = d.get("_base_run"), d.get("_new_run")
    s = "black = observed"
    if b is not None and "bnd_base_dens" in d:
        s += "  ·  orange = HRRR %sZ baseline (%.0f h fcst)" % (b.strftime("%H"), d["_base_fh"])
    if n is not None and "bnd_new_dens" in d:
        s += "  ·  blue = HRRR %sZ (%.0f h)" % (n.strftime("%H"), d["_new_fh"])
    return s


def _bnd(kind, title, what, levels):
    def show(d):
        return np.maximum.reduce([d.get("bnd_%s_%s" % (w, kind), np.zeros_like(d["stp"], bool)).astype(float)
                                  for w in ("obs", "base", "new")])
    return dict(title=title,
                units=lambda d: "Shaded: observed %s  ·  boundaries:\n%s" % (what, _bnd_runs(d)),
                fill=(lambda d: d.get("bnd_obs_%s_g" % kind), levels, "Greys", "max"),
                over=[("bnd", kind), RADAR], needs="bnd_obs_" + kind,
                needs_why="The boundary check isn't available for this time.",
                show=(show, 1.0, "no boundaries found, observed or forecast"))


PRODUCTS = {
    "bnddens": _bnd("dens", "Fronts + outflow boundaries: observed vs HRRR",
                    "temperature/density contrast (K per 100 km)", [3, 4, 6, 8, 12, 16]),
    "bndmoist": _bnd("moist", "Moisture boundaries (dryline): observed vs HRRR",
                     "dewpoint contrast (F per 100 km)", [8, 12, 16, 24, 32, 48]),
    "tddep": _dep("dtd", "Dewpoint: observed vs HRRR forecast", "Dewpoint (F)", "moister",
                  why="observed dewpoints are within 2F of both HRRR runs"),
    "tdep": _dep("dt", "Temperature: observed vs HRRR forecast", "Temperature (F)", "warmer",
                 why="observed temperatures are within 2F of both HRRR runs"),
    "cindep": _dep("dcin", "Cap (MLCIN): observed vs HRRR forecast",
                   "MLCIN (J/kg) where observed or forecast MLCAPE is 250+ (worse than -300 counts as -300)",
                   "cap weaker",
                   levels=CAP_LEVELS, lines=CAP_LINES, thr=25,
                   why="the observed cap is within 25 J/kg of both HRRR runs wherever there's instability"),
    "sfc": dict(title="Surface: dewpoint, pressure, wind", units="Dewpoint (F)",
                fill=(lambda d: f_of(d["td2"]), [40, 45, 50, 55, 58, 60, 62, 64, 66, 68, 70, 72, 75], "YlGnBu", "both"),
                over=[("isobars",), ("temp",), ("barbs", "u10", "v10")]),
    "mfc": dict(title="Moisture convergence + surface wind", units="Moisture flux convergence (g/kg per hour)",
                fill=(lambda d: d["mfc"], [0.5, 1, 2, 3, 4, 6, 8, 10], "Purples", "max"),
                over=[("td_line", 60), ("barbs", "u10", "v10"), RADAR],
                show=(lambda d: np.where(f_of(d["td2"]) >= 50, d["mfc"], np.nan), 2.0,
                      "no moisture convergence of 2+ g/kg per hour with dewpoints of 50F or more")),
    "sbcape": dict(title="Surface-based CAPE + CIN", units="SBCAPE (J/kg)  ·  dashed blue: SBCIN -25, hatched: worse than -100",
                   fill=(lambda d: d["sbcape"], [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000], "YlOrBr", "max"),
                   over=[_cin_hatch("sbcin"), RADAR],
                   show=(lambda d: d["sbcape"], 250, "no SBCAPE of 250 J/kg or more")),
    "mlcape": dict(title="Mixed-layer CAPE + CIN (100 mb)", units="MLCAPE (J/kg)  ·  dashed blue: MLCIN -25, hatched: worse than -100",
                   fill=(lambda d: d["mlcape"], [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000], "YlOrBr", "max"),
                   over=[_cin_hatch("mlcin"), RADAR],
                   show=(lambda d: d["mlcape"], 250, "no MLCAPE of 250 J/kg or more")),
    "mucape": dict(title="Most-unstable CAPE", units="MUCAPE (J/kg)",
                   fill=(lambda d: d["mucape"], [100, 250, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000], "YlOrBr", "max"),
                   over=[RADAR],
                   show=(lambda d: d["mucape"], 250, "no MUCAPE of 250 J/kg or more")),
    "lcl": dict(title="Mixed-layer LCL height", units="MLLCL (m above ground)  ·  lower favours tornadoes",
                fill=(lambda d: np.where(d["mlcape"] > 50, d["mllcl"], np.nan), [500, 750, 1000, 1250, 1500, 2000, 2500],
                      "PuBu_r", "both"),
                over=[],
                show=(lambda d: d["mlcape"], 250, "no MLCAPE of 250 J/kg or more, so LCL heights don't matter here")),
    "srh1": dict(title="0-1 km storm-relative helicity + Bunkers right mover", units="SRH 0-1 km (m2/s2)",
                 fill=(lambda d: d["srh1"], [50, 100, 150, 200, 250, 300, 400, 500, 600], "RdPu", "max"),
                 over=[("arrows", "rm_u", "rm_v"), RADAR],
                 show=(lambda d: np.where(d["mlcape"] >= 100, d["srh1"], np.nan), 100,
                       "no 0-1 km SRH of 100+ where there's instability (MLCAPE 100+)")),
    "srh1obs": dict(title="0-1 km SRH: radar-observed vs MesoXV",
                    units="At each radar: observed minus MesoXV 0-1 km SRH (m2/s2)  ·  + / orange = radar measures more than MesoXV has",
                    fill=(lambda d: d["srh1"], [50, 100, 150, 200, 250, 300, 400, 500, 600], "RdPu", "max"),
                    over=[("vad",), RADAR], show="vad"),
    "srh3": dict(title="0-3 km storm-relative helicity + Bunkers right mover", units="SRH 0-3 km (m2/s2)",
                 fill=(lambda d: d["srh3"], [100, 150, 200, 250, 300, 400, 500, 600, 800], "RdPu", "max"),
                 over=[("arrows", "rm_u", "rm_v"), RADAR],
                 show=(lambda d: np.where(d["mucape"] >= 100, d["srh3"], np.nan), 150,
                       "no 0-3 km SRH of 150+ where there's instability (MUCAPE 100+)")),
    "shear": dict(title="0-6 km bulk shear", units="0-6 km shear (kt)",
                  fill=(lambda d: d["bwd6"] * KT, [30, 35, 40, 45, 50, 60, 70, 80], "Blues", "max"),
                  over=[("barbs", "shr6_u", "shr6_v"), RADAR],
                  show=(lambda d: np.where(d["mucape"] >= 100, d["bwd6"] * KT, np.nan), 35,
                        "no 0-6 km shear of 35+ kt where there's instability (MUCAPE 100+)")),
    "stp": dict(title="Significant tornado parameter (fixed layer)", units="STP  ·  dashed blue: MLCIN -25, hatched: worse than -100",
                fill=(lambda d: d["stp"], [0.5, 1, 2, 3, 4, 6, 8, 10], "magma_r", "max"),
                over=[_cin_hatch("mlcin"), RADAR],
                show=(lambda d: d["stp"], 0.5, "no STP of 0.5 or more")),
    "lowcape": dict(title="Low-CAPE tornado setup: low / medium / high",
                    units="Where there is any CAPE and 35+ kt of 0-6 km shear  ·  STP and storms (40+ dBZ) count within 40 km (25 mi)\n"
                          "hatched: over 1000 J/kg of CAPE, check the STP map too  ·  an index from past winter days, not a probability",
                    fill=(lambda d: d["lowcape"], [0.5, 1.5, 2.5, 3.5], LC_CMAP, "neither"), ticks=LC_TICKS,
                    over=[("lc_more",), ("radar", "edge")], needs="lowcape", needs_why="The low-CAPE check failed for this frame.",
                    show="lowcape"),
    "scp": dict(title="Supercell composite (fixed layer)", units="SCP",
                fill=(lambda d: d["scp"], [1, 2, 4, 6, 8, 12, 16, 20], "BuPu", "max"),
                over=[_cin_hatch("mlcin"), RADAR],
                show=(lambda d: d["scp"], 1, "no SCP of 1 or more")),
    "tvis": dict(title="Tornado visibility: HP / Classic / LP",
                 units="Where STP >= 0.5. Storm-relative wind at the anvil (300 mb) or at the surface, "
                       "whichever is stronger, nudged by PW  ·  hatched: critical angle 85-95°",
                 fill=(lambda d: np.where(d["stp"] >= 0.5, d["tvis"], np.nan), TV_LEVELS, TV_CMAP, "neither"),
                 over=[("crit",), RADAR],
                 ticks=([0.2, 0.5, 0.8], ["HP (anvil SR wind 40 kt or less)", "Classic", "LP (60 kt or more)"]),
                 show=(lambda d: d["stp"], 0.5, "no STP of 0.5 or more, so no tornado environment to rate")),
    "lr75": dict(title="700-500 mb lapse rate", units="Lapse rate (C/km)",
                 fill=(lambda d: d["lr75"], [6, 6.5, 7, 7.5, 8, 8.5, 9], "Oranges", "max"),
                 over=[],
                 show=(lambda d: d["lr75"], 7.0, "no 700-500 mb lapse rates of 7 C/km or more")),
    "pchg": dict(title="1-hour pressure change", units="Sea-level pressure change over the last hour (mb)  ·  purple = falling",
                 fill=(lambda d: d.get("dmslp1h"), [-4, -3, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 3, 4], "PuOr_r", "both"),
                 over=[("isobars",), RADAR], needs="dmslp1h",
                 show=(lambda d: np.abs(d["dmslp1h"]), 1.0, "no pressure changes of 1 mb or more in the last hour")),
    "capechg": dict(title="1-hour MLCAPE change", units="MLCAPE change over the last hour (J/kg)  ·  orange = rising",
                    fill=(lambda d: d.get("dmlcape1h"), [-1500, -1000, -500, -250, -100, 100, 250, 500, 1000, 1500], "PuOr_r", "both"),
                    over=[_cin_hatch("mlcin"), RADAR], needs="dmlcape1h",
                    show=(lambda d: np.abs(d["dmlcape1h"]), 250, "no MLCAPE changes of 250+ J/kg in the last hour")),
    "tcdep": dict(title="Convective temperature: observed vs needed",
                  units="Purples: degrees (F) still to go  ·  oranges: reached, by the chance of a NEW storm within ~90 min"
                        " (mid/low-level humidity, surface convergence,\nboundary nearby; fitted on 5 test days)  ·"
                        " dashed: convective temperature (F)  ·  needs 250+ J/kg CAPE; a cap above cloud base counts too",
                  fill=(_tc_fill, TC_LEVELS, TC_CMAP, "min"), ticks=TC_TICKS,
                  over=[("tc_lines",), RADAR],
                  show=(lambda d: np.where(np.isfinite(d["tconv"]), 1.0, np.nan), 1.0,
                        "no surface-based storms possible from heating alone (more than 36F of warming needed)")),
    "tcprob": dict(title="Chance to reach the convective temperature today",
                   units=lambda d: ("Chance (%%): share of the last %d HRRR runs whose warming until %s, started from the observed temperature now,"
                                    " reaches it\nhatched: already reached  ·  the convective temperature is kept as it is now"
                                    " (the profile aloft isn't re-forecast)"
                                    % (d.get("_tc_runs", 6), d["_tc_end"].strftime("%HZ") if d.get("_tc_end") else "01Z")),
                   fill=(lambda d: d.get("tc_prob"), [10, 30, 50, 70, 90], "Oranges", "max"),
                   over=[("tc_reached",), RADAR], needs="tc_prob",
                   needs_why="Only during the heating day (12Z-01Z) with at least 3 recent HRRR runs.",
                   show=(lambda d: d["tc_prob"], 10, "no chance of 10% or more to reach the convective temperature")),
    "cinchg": dict(title="1-hour MLCIN change (cap weakening)", units="MLCIN change over the last hour (J/kg), where unstable then and now  ·  orange = cap weakening",
                   fill=(lambda d: d.get("dmlcin1h"), [-100, -50, -25, -10, 10, 25, 50, 100], "PuOr_r", "both"),
                   over=[("cin_line", "mlcin"), RADAR], needs="dmlcin1h",
                   show=(lambda d: np.abs(d["dmlcin1h"]), 25, "no MLCIN changes of 25+ J/kg in unstable air in the last hour")),
}
ORDER = ["sfc", "mfc", "pchg", "tddep", "tdep", "cindep", "bnddens", "bndmoist", "sbcape", "mlcape", "mucape", "capechg", "cinchg", "tcdep", "tcprob", "lcl", "lr75",
         "srh1", "srh1obs", "srh3", "shear", "stp", "lowcape", "tvis", "scp"]

_FEATURES = {}


def _region_features(key, extent):
    if key not in _FEATURES:
        w, e, s, n = extent
        bb = box(w - 1, s - 1, e + 1, n + 1)
        counties = [g for g in cfeature.NaturalEarthFeature("cultural", "admin_2_counties", "10m").geometries()
                    if g.intersects(bb)]
        _FEATURES[key] = counties
    return _FEATURES[key]


def region_mask(grid, region):
    w, e, s, n = REGIONS[region][1]
    return (grid.lon >= w) & (grid.lon <= e) & (grid.lat >= s) & (grid.lat <= n)


def worth_showing(d, grid, product, region):
    """(True, "") or (False, why): skip maps with nothing worth seeing in the region.
    The thresholds live in each product's `show` rule above."""
    spec = PRODUCTS[product]
    if spec.get("needs") and spec["needs"] not in d:
        return False, spec.get("needs_why", "This map needs the frame from an hour earlier.")
    rule = spec.get("show")
    if rule is None:
        return True, ""
    name = REGIONS[region][0]
    if rule == "vad":
        w, e, s, n = REGIONS[region][1]
        pts = [o for o in d.get("_vad", []) if w <= o["lon"] <= e and s <= o["lat"] <= n]
        if not pts:
            return False, "No radar wind profiles reaching 1 km in %s at this time." % name
        if max(max(o["obs"], o["ana"]) for o in pts) < 100:
            return False, "Nothing to show in %s: no radar measures (or MesoXV has) 0-1 km SRH of 100+." % name
        return True, ""
    if rule == "lowcape":
        m = region_mask(grid, region)
        lv, more = d["lowcape"][m] >= 1, d["lc_more"][m] > 0
        if not lv.any():
            return False, ("Nothing to show in %s: no low-CAPE tornado setup (STP of 0.2+ with 35+ kt of 0-6 km "
                           "shear)." % name)
        if more.sum() > 0.5 * lv.sum():           # spring: the usual STP map is the one to use
            return False, "Most of the tornado setup in %s has more than 1000 J/kg of CAPE: use the STP map." % name
        return True, ""
    fn, thr, why = rule
    vals = np.asarray(fn(d))[region_mask(grid, region)]
    if np.isfinite(vals).any() and np.nanmax(vals) >= thr:
        return True, ""
    return False, "Nothing to show in %s: %s." % (name, why)


def _thin_step(shape, target=26):
    return max(1, int(round(max(shape) / target)))


def render(d, grid, product, region, label, source):
    """PNG bytes for one product/region. d = frame dict, grid = AnalysisGrid."""
    spec = PRODUCTS[product]
    name, extent = REGIONS[region]
    x, y = grid.x, grid.y
    # figure shaped like the region in the map projection
    pts = HRRR_CRS.transform_points(PC, np.array([extent[0], extent[1], extent[0], extent[1]]),
                                    np.array([extent[2], extent[2], extent[3], extent[3]]))
    aspect = (pts[:, 1].max() - pts[:, 1].min()) / (pts[:, 0].max() - pts[:, 0].min())
    w_in = 11.0
    h_in = w_in * aspect + 1.55            # map + 0.25 in title strip + 1.3 in colour bar / credits
    fig = plt.figure(figsize=(w_in, h_in), dpi=110)
    ax = fig.add_axes([0.01, 1.3 / h_in, 0.98, (w_in * aspect) / h_in], projection=HRRR_CRS)
    ax.set_extent(extent, crs=PC)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f4f2ee", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dfe7ee", zorder=0)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor="#dfe7ee", edgecolor="#9fb0bf", lw=0.4, zorder=0)

    fn, levels, cmap, extend = spec["fill"]
    field = fn(d)
    cs = None
    if field is not None:
        cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
        norm = BoundaryNorm(levels, cm.N, extend=extend)
        cs = ax.contourf(x, y, field, levels=levels, cmap=cm, norm=norm, extend=extend,
                         transform=HRRR_CRS, alpha=0.88, zorder=1)
    else:
        ax.text(0.5, 0.5, "Needs an hour of earlier frames", transform=ax.transAxes,
                ha="center", va="center", fontsize=15, color=INK)

    st = _thin_step(field.shape if field is not None else d["u10"].shape)
    cs_override = None
    for ov in spec["over"]:
        kind = ov[0]
        if kind == "cin":
            cin = np.nan_to_num(d[ov[1]], nan=0.0)
            ax.contourf(x, y, cin, levels=[-1e4, -100], colors="none", hatches=["////"],
                        transform=HRRR_CRS, zorder=2)
            ax.contour(x, y, cin, levels=[-100, -25], colors=BLUE, linewidths=[1.1, 0.7],
                       linestyles=["solid", "dashed"], transform=HRRR_CRS, zorder=2)
        elif kind == "cin_line":
            cin = np.nan_to_num(d[ov[1]], nan=0.0)
            ax.contour(x, y, cin, levels=[-100, -50, -25], colors=BLUE, linewidths=[1.2, 0.9, 0.7],
                       transform=HRRR_CRS, zorder=2)
        elif kind == "isobars":
            p = d["mslp"]
            lv = np.arange(np.floor(np.nanmin(p) / 2) * 2, np.nanmax(p) + 2, 2)
            c = ax.contour(x, y, p, levels=lv, colors=INK, linewidths=0.9, transform=HRRR_CRS, zorder=3)
            ax.clabel(c, fmt="%d", fontsize=8, inline=True)
        elif kind == "temp":
            t = f_of(d["t2"])
            lv = np.arange(np.floor(np.nanmin(t) / 5) * 5, np.nanmax(t) + 5, 5)
            c = ax.contour(x, y, t, levels=lv, colors="#b0563a", linewidths=0.6, linestyles="dashed",
                           transform=HRRR_CRS, zorder=3)
            ax.clabel(c, fmt="%d", fontsize=7, inline=True)
        elif kind == "td_line":
            c = ax.contour(x, y, f_of(d["td2"]), levels=[ov[1]], colors="#2a7f62", linewidths=1.3,
                           transform=HRRR_CRS, zorder=3)
            ax.clabel(c, fmt="%dF Td", fontsize=8, inline=True)
        elif kind == "barbs":
            u, v = d[ov[1]] * KT, d[ov[2]] * KT
            ax.barbs(x[::st], y[::st], u[::st, ::st], v[::st, ::st], length=5.2, linewidth=0.55,
                     color=INK, transform=HRRR_CRS, zorder=4)
        elif kind == "bnd":
            # forecast boundaries under the observed ones: baseline big orange dots, newest
            # small blue, observed black on top (a dotted line at 6 km spacing)
            from matplotlib.lines import Line2D
            handles = []
            for who, col, size, lab in (("base", BND_BASE, 22, "HRRR baseline"), ("new", BND_NEW, 7, "HRRR newest"),
                                        ("obs", BND_OBS, 9, "observed")):
                m = d.get("bnd_%s_%s" % (who, ov[1]))
                if m is None:
                    continue
                rows, cols = np.nonzero(m)
                ax.scatter(x[cols], y[rows], s=size, c=col, linewidths=0, transform=HRRR_CRS, zorder=6)
                handles.append(Line2D([], [], ls="", marker="o", ms=size ** 0.5 + 1, color=col, label=lab))
            if handles:                     # in the bottom strip, left of the colour bar
                fig.legend(handles=handles[::-1], loc="lower left", fontsize=8, frameon=False,
                           bbox_to_anchor=(0.01, 0.3 / fig.get_figheight()), handletextpad=0.2)
        elif kind == "tc_lines":
            tcf = f_of(d["tconv"])
            if np.isfinite(tcf).any():
                lv = np.arange(np.floor(np.nanmin(tcf) / 5) * 5, np.nanmax(tcf) + 5, 5)
                c = ax.contour(x, y, gaussian_filter(np.nan_to_num(tcf, nan=np.nanmean(tcf)), 1.0), levels=lv,
                               colors="#333333", linewidths=0.6, linestyles="dashed", transform=HRRR_CRS, zorder=3)
                ax.clabel(c, fmt="%dF", fontsize=7, inline=True)
        elif kind == "tc_reached":
            got = np.nan_to_num(d["t2"] - d["tconv"], nan=-99.0)
            if (got >= 0).any():
                with matplotlib.rc_context({"hatch.color": INK, "hatch.linewidth": 0.6}):
                    ax.contourf(x, y, got, levels=[0, 1e4], colors=[matplotlib.colors.to_rgba(INK, 0.02)],
                                hatches=["////"], transform=HRRR_CRS, zorder=2)
        elif kind == "dep_lines":
            a = d.get(ov[1])
            if a is not None and np.isfinite(a).any():
                halo = [pe.withStroke(linewidth=1.6, foreground="white")]
                for lev, lw in (ov[2] if len(ov) > 2 else DEP_LINES):
                    c = ax.contour(x, y, a, levels=[lev], colors=DEP_POS if lev > 0 else DEP_NEG,
                                   linewidths=lw, linestyles="solid" if lev > 0 else "dashed",
                                   transform=HRRR_CRS, zorder=3)
                    c.set_path_effects([pe.withStroke(linewidth=lw + 1.2, foreground="white")])
                    for t in ax.clabel(c, fmt="%+d", fontsize=7.5, inline=True):
                        t.set_path_effects(halo)
        elif kind == "lc_more":
            more = d["lc_more"]
            if more.any():
                with matplotlib.rc_context({"hatch.color": "#ffffff", "hatch.linewidth": 0.7}):
                    ax.contourf(x, y, more, levels=[0.5, 1.5], colors=[matplotlib.colors.to_rgba("#ffffff", 0.02)],
                                hatches=["////"], transform=HRRR_CRS, zorder=2)
        elif kind == "radar":
            if d.get("refl") is not None:
                z = gaussian_filter(d["refl"], 0.6)
                if len(ov) > 1:                       # white edge, for maps with dark shading
                    ax.contour(x, y, z, levels=[35, 50], colors="white", linewidths=[2.0, 2.6], transform=HRRR_CRS, zorder=4)
                ax.contour(x, y, z, levels=[35, 50], colors=["#5a5a5a", "#111111"], linewidths=[0.6, 1.1],
                           transform=HRRR_CRS, zorder=4)
        elif kind == "vad":
            pts = d.get("_vad", [])
            if pts:
                vlev = [-150, -100, -50, -25, 25, 50, 100, 150]
                vcm = plt.get_cmap("PuOr_r")
                vnorm = BoundaryNorm(vlev, vcm.N, extend="both")
                vs = ax.scatter([o["x"] for o in pts], [o["y"] for o in pts], c=[o["diff"] for o in pts],
                                cmap=vcm, norm=vnorm, s=190, edgecolors=INK, linewidths=0.9,
                                transform=HRRR_CRS, zorder=6)
                for o in pts:
                    ax.text(o["x"], o["y"], "  %+d" % o["diff"], transform=HRRR_CRS, fontsize=8.5,
                            fontweight="bold", color=INK, ha="left", va="center", zorder=7, clip_on=True,
                            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
                cs_override = (vs, vlev)
                if cs is not None:
                    cs.set_alpha(0.4)               # SRH shading as background only
        elif kind == "crit":
            # Tornado Visibility's critical-angle band (85-95 deg) inside the STP mask: light-grey
            # hatching over a near-invisible real fill (fill 'none' can hatch the whole axes)
            ca = d["crit"]
            band = ((ca >= 85) & (ca <= 95) & (d["stp"] >= 0.5)).astype(np.float32)
            fav = gaussian_filter(band, 2.0 / grid.step)
            if (fav > 0.5).any():
                with matplotlib.rc_context({"hatch.color": "#dddddd", "hatch.linewidth": 0.6}):
                    ax.contourf(x, y, fav, levels=[0.5, 1.01], colors=[matplotlib.colors.to_rgba("#dddddd", 0.45)],
                                hatches=["////"], transform=HRRR_CRS, zorder=2)
                ax.contour(x, y, fav, levels=[0.5], colors="#dddddd", linewidths=0.8, alpha=0.75,
                           transform=HRRR_CRS, zorder=2)
        elif kind == "arrows":
            u, v = d[ov[1]] * KT, d[ov[2]] * KT
            q = ax.quiver(x[::st], y[::st], u[::st, ::st], v[::st, ::st], color=INK, scale=900, width=0.0022,
                          transform=HRRR_CRS, zorder=4)
            ax.quiverkey(q, 0.97, -0.035, 40, "40 kt storm motion", labelpos="W", fontproperties={"size": 8})

    ax.add_geometries(_region_features(region, extent), PC, facecolor="none", edgecolor="#9a9a9a",
                      linewidth=0.25, zorder=5)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#3b3b3b", linewidth=0.8, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#3b3b3b", linewidth=0.9, zorder=5)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#3b3b3b", linewidth=0.7, zorder=5)

    fig.text(0.012, 0.995, "MesoXV  ·  %s" % spec["title"], ha="left", va="top", fontsize=12.5,
             fontweight="bold", color=INK)
    fig.text(0.988, 0.995, label, ha="right", va="top", fontsize=11.5, fontweight="bold", color=INK)
    if cs_override is not None:                 # the radar map's colour bar is the difference scale
        cs, levels = cs_override
    if cs is not None:
        cax = fig.add_axes([0.2, 0.78 / h_in, 0.6, 0.22 / h_in])
        cb = fig.colorbar(cs, cax=cax, orientation="horizontal", ticks=levels)
        if spec.get("ticks") and cs_override is None:
            cb.set_ticks(spec["ticks"][0], labels=spec["ticks"][1])
        cb.ax.tick_params(labelsize=8)
        cb.set_label(spec["units"](d) if callable(spec["units"]) else spec["units"], fontsize=9)
    fig.text(0.012, 0.06 / h_in, source, ha="left", va="bottom", fontsize=7.5, color="#555")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    # 256-colour palette PNG: about a third of the size, no visible difference on these maps
    from PIL import Image
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    out = io.BytesIO()
    img.save(out, format="PNG", optimize=True)
    return out.getvalue()
