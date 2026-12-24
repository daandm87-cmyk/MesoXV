# MesoXV

**A 15-minute mesoanalysis for storm chasing.** SPC's mesoanalysis refreshes every
hour from the RAP model and hourly surface observations. MesoXV refreshes the
surface every 15 minutes: NOAA's RTMA Rapid Update surface analysis (2.5 km)
underneath the latest HRRR profile, recomputed SPC-style on a 6 km grid.

Live page (when running): https://daandm87-cmyk.github.io/MesoXV/

## Maps

| Group | Maps |
|---|---|
| Surface | dewpoint, isobars, wind · moisture flux convergence · 1-hour pressure change |
| Observed vs forecast | dewpoint, temperature and cap (MLCIN): observed minus the baseline HRRR run (shaded) and the newest run (outlines) · boundary position: fronts + outflow boundaries, moisture boundaries (dryline), observed vs both runs |
| Instability | SB / ML (100 mb) / MU CAPE with CIN · 1-hour MLCAPE change · 1-hour MLCIN change (cap weakening) · convective temperature: observed vs needed · chance to reach it today · ML LCL height · 700-500 mb lapse rate |
| Wind shear | 0-1 and 0-3 km SRH with Bunkers right-mover motion · 0-6 km bulk shear |
| Composites | STP (fixed layer) · low-CAPE tornado setup (low / medium / high) · tornado visibility (HP / Classic / LP) · SCP (fixed layer) |

US units (F, kt, J/kg, m2/s2, mb); times in US Central and UTC. Palettes avoid
red/green contrasts.

## How it works

1. **Surface, every 15 min:** RTMA Rapid Update analysis (2 m temperature and
   dewpoint, surface pressure, 10 m wind). It posts about 15-18 minutes after its
   valid time, so each frame is that far behind real time.
2. **Aloft, hourly:** HRRR pressure levels (25 mb spacing up to 850 mb, 50 mb above),
   interpolated in time between two forecast hours of the newest run that would
   actually be available at that moment.
3. **Column:** the RTMA surface replaces HRRR's, and the surface difference in
   potential temperature and moisture is mixed up through HRRR's boundary layer.
4. **Parcels and winds:** surface-based, 100 mb mixed-layer and most-unstable
   parcels (pseudo-adiabatic, virtual temperature); Bunkers right mover with SPC's
   convention (0-6 km non-pressure-weighted mean wind); SRH from the RTMA 10 m wind up.

**Tornado visibility** uses the formula of the companion Tornado Visibility map: the
stronger of the anvil-level (300 mb) and surface storm-relative winds, nudged by
precipitable water, shown where STP is 0.5 or more, with the critical-angle band
(85-95 degrees) hatched. Here the surface wind is the 15-minute RTMA analysis and the
storm motion is the SPC-convention Bunkers right mover.

**Low-CAPE tornado setup** is for high-shear, low-CAPE days, mostly in the cool season,
when STP stays under its usual cut-offs. It needs some CAPE and 35+ kt of 0-6 km shear,
and counts STP and storms (40+ dBZ on radar) within 40 km: low = STP 0.2+, medium = STP
0.5+ with a storm, high = STP 1+ with a storm (the same levels as HRRR Trends' forecast
map). White hatching marks more than 1000 J/kg of CAPE; when most of the setup is like that
(spring), the map is skipped and STP is the one to use. Checked on 56 frames from Nov-Mar
2020-2025 in the Ohio Valley, with 126 tornadoes: high covered 3 % of the area with 14 times
the average tornado rate, medium 2 % with 6 times. Medium or high showed up in 23 of 25
tornado frames, but also in 17 of 31 frames from days with an SPC tornado risk and no
tornado, and 38 of the 126 tornadoes were outside every level. It's an index, not a probability.

**Observed vs forecast** is the start of an early-warning set: where is the real
atmosphere drifting away from the forecast? The 15-minute RTMA dewpoint and temperature
minus what HRRR forecast for that same moment, on land only, lightly smoothed:

- **Shaded:** against the baseline run, the newest 00/06/12/18Z HRRR (the run a chase
  day is usually planned on), so the forecast hour grows through the day.
- **Outlines:** against the newest run, at 4/6/8F, thicker for bigger differences
  (dashed = drier or cooler). In the first hour after a 00/06/12/18Z run arrives the
  newest run *is* the baseline, so the outlines use the run an hour older.
- Orange = more moisture or heating than forecast, purple = less.
- **Cap (MLCIN):** the observed cap is this frame's own MLCIN (RTMA surface under the
  newest HRRR profile); the forecast cap is the same parcel code run on each HRRR run's own
  surface and profile for that moment. Shown only where the observed or the forecast air
  has MLCAPE of 250+; CIN worse than -300 (or no LFC at all) counts as -300. Orange = cap
  weaker than forecast (opening early), purple = stronger (still capped).

**Boundary position** finds boundaries the same way in the observed surface and in both
HRRR runs, so their positions can be compared directly: black = observed, orange =
baseline run, blue = newest run. A boundary is a ridge line of the sharpest contrast
(smoothed 18 km, pieces of 150 km or more): density (virtual temperature + g/cp x height,
6 K per 100 km or more) for cold fronts, warm fronts and outflow boundaries, and 2 m
dewpoint (15 F per 100 km or more) for drylines and moist edges. The shading is how sharp
the observed contrast is. Water is left out before smoothing so coastlines don't count.

The forecast side of all observed-vs-forecast maps uses HRRR's 15-minute output at exactly
the frame's time (blending two hours would smear a moving front into two half-fronts).

**Convective temperature** is the surface temperature at which a parcel with the 100 mb
mixed-layer moisture, heated at the surface, rises freely all the way: no more than 10 J/kg
of negative area anywhere between the surface and its equilibrium level, and at least
250 J/kg of CAPE. That also counts a cap above cloud base (a 700 mb warm nose), which the
textbook cloud-base construction misses. The map shows the observed temperature minus it:
purples = degrees still to go. (A parcel can't start colder than the air it sits in, so
"how far above" isn't measurable.)

Reaching it doesn't mean storms everywhere, so **reached** is split into three oranges by
the chance of a new storm within about 90 minutes: cumulus likely (under 8 %), storms
possible (8-20 %), storms favoured (20 % or more). The chance comes from a logistic model
fitted on a radar check of five days (2026-04-17, 04-29, 06-11, 06-21 and 2025-07-10, about
400,000 reached points without a storm nearby yet; `check_trigger.py`). What separates
storms from cumulus, in order: 700-500 mb and 850-700 mb humidity (dry air aloft mixes into
thermals and kills them), surface convergence, and a boundary nearby. HRRR's 700 mb
vertical motion added nothing. Checked on each day while fitted on the other four: when it
says 0-5 % about 4 % got storms, when it says 30 %+ about 32 % did.

**Chance to reach it today** comes from the last 6 HRRR runs: each run's remaining
warming until 01Z is added to the observed temperature now (the run's current error fades
out over about 3 hours), and the chance is the share of runs whose afternoon maximum
reaches the convective temperature. The convective temperature is kept as it is now; the
profile aloft isn't re-forecast. Shown during the heating day (12Z-01Z).

Checked against MetPy on identical soundings (CAPE within 2-5 %, CIN and LCL height
essentially identical) and against HRRR's own CAPE fields (correlation 0.995-0.998).

**Differences from SPC's pages:** STP and SCP use the fixed-layer formulas (SPC's
headline maps use effective-layer versions), and HRRR rather than RAP supplies the
profile above the surface.

## Running it

GitHub Actions, on demand (the `MesoXV` workflow):

- **Live:** set `hours` (up to 12). A new frame every 15 minutes, the last 3 hours
  kept on the page. Jobs longer than ~5 hours hand over to a fresh job by themselves.
- **Replay:** set `replay` to a UTC window, e.g. `2026-04-17T19:00/2026-04-18T01:00`.

Locally:

```
pip install -r requirements.txt
python run.py --start 2026-04-17T19:00 --end 2026-04-18T01:00 --regions iowa,midwest
python run.py --live --hours 6
```

The site is written to `docs/` (open it through a local web server, e.g.
`python -m http.server` in that folder).

## Data

NOAA RTMA Rapid Update and HRRR from the NOAA Open Data Dissemination program on AWS
(`noaa-rtma-pds`, `noaa-hrrr-bdp-pds`). Map outlines: Natural Earth.
