"""Surface boundaries: fronts, outflow boundaries and drylines as ridge lines of the
sharpest contrast, found the same way in the observed (RTMA) and forecast (HRRR) surface
so their positions can be compared.

Two kinds, each its own map:
- density: virtual temperature + g/cp * terrain height (a "dry static" form of theta-v).
  Cold fronts, warm fronts and outflow boundaries are density edges.
- moisture: 2 m dewpoint. Drylines, and the moist edge of fronts and outflow.

Method (ridge detection as in Storm Organization's convergence boundaries): smooth,
take the gradient magnitude G, and keep points where G is a local maximum across the
boundary (Hessian of G), above a threshold, in pieces at least MIN_LEN_KM long.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# Tuned on 2026-06-11 20Z (Midwest): 3 K / 8 F per 100 km with 12 km smoothing drew
# ~24,000 km of "boundaries" (uneven heating, terrain); 8 K lost the western half of the
# outflow boundary the storms formed on. 6 K / 15 F, 18 km, 150 km kept the cold front,
# the outflow boundary and the lake breeze and little else.
SMOOTH_KM = 18.0          # gaussian sigma before the gradient: RTMA speckle out, boundaries in
DENS_MIN = 6.0            # K per 100 km: weakest density contrast that counts
MOIST_MIN = 15.0          # F per 100 km: weakest dewpoint contrast that counts
MIN_LEN_KM = 150.0        # drop shorter pieces (Storm Organization uses 150 km too)
MAX_TERRAIN_M = 2000.0    # like Storm Organization: no mountain "boundaries"
G_CP = 9.81 / 1004.0


def density_temp(t, q, zs):
    """K. Virtual temperature plus g/cp * height: moves with theta-v at the surface."""
    return t * (1 + 0.608 * q) + G_CP * zs


def _smooth(a, sigma):
    ok = np.isfinite(a)
    num = ndimage.gaussian_filter(np.where(ok, a, 0.0), sigma)
    den = ndimage.gaussian_filter(ok.astype(np.float32), sigma)
    return np.where(den > 0.5, num / np.maximum(den, 1e-6), np.nan)


def _sample(f, rows, cols):
    return ndimage.map_coordinates(np.nan_to_num(f, nan=0.0), [rows, cols], order=1, mode="nearest")


def ridges(field, dx_m, thr, mask):
    """(ridge bool array, gradient magnitude per 100 km). field: 2-D, rows south->north."""
    f = _smooth(field, SMOOTH_KM * 1000.0 / dx_m)
    gy, gx = np.gradient(f, dx_m)
    g = np.hypot(gx, gy) * 1e5                         # per 100 km
    g = np.where(np.isfinite(g), g, 0.0)
    cy, cx = np.gradient(g, dx_m)
    hyy, hyx = np.gradient(cy, dx_m)
    hxy, hxx = np.gradient(cx, dx_m)
    hxy = 0.5 * (hxy + hyx)
    tr2 = 0.5 * (hxx + hyy)
    disc = np.sqrt((0.5 * (hxx - hyy)) ** 2 + hxy ** 2)
    lam1 = tr2 - disc                                   # most negative curvature: across the ridge
    va = np.stack([hxy, lam1 - hxx])
    vb = np.stack([lam1 - hyy, hxy])
    use_a = np.hypot(*va) >= np.hypot(*vb)
    nxv = np.where(use_a, va[0], vb[0])
    nyv = np.where(use_a, va[1], vb[1])
    nrm = np.hypot(nxv, nyv)
    nrm[nrm == 0] = 1.0
    nxv, nyv = nxv / nrm, nyv / nrm
    rr, cc = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(np.float32)
    ahead = _sample(g, rr + nyv, cc + nxv)
    behind = _sample(g, rr - nyv, cc - nxv)
    r = (g >= ahead) & (g >= behind) & (g >= thr) & (lam1 < 0) & mask
    r[:2, :] = r[-2:, :] = False
    r[:, :2] = r[:, -2:] = False
    lab, n = ndimage.label(r, structure=np.ones((3, 3)))
    if n:
        size = ndimage.sum(r, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = size * dx_m / 1000.0 >= MIN_LEN_KM
        r = keep[lab]
    return r, g.astype(np.float32)


def find(t, td, q, zs, land, dx_m):
    """Both kinds for one surface. t, td in K; q kg/kg; zs m; land bool.
    The contrast fields (*_g) are blanked off land / high terrain like the ridges."""
    mask = land & (zs < MAX_TERRAIN_M)
    # water out BEFORE smoothing: otherwise every coastline is a land/lake "boundary"
    dens, g_d = ridges(np.where(land, density_temp(t, q, zs), np.nan), dx_m, DENS_MIN, mask)
    moist, g_m = ridges(np.where(land, td * 1.8, np.nan), dx_m, MOIST_MIN, mask)
    return {"dens": dens, "dens_g": np.where(mask, g_d, np.nan), "moist": moist,
            "moist_g": np.where(mask, g_m, np.nan)}
