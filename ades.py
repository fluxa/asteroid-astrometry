"""Write an ADES PSV report from measure.py's results. It writes a file; it never sends anything.

Selection (per object and night):
  - the fit succeeded, SNR >= 5, and no catalogue star (up to 2 mag fainter than the asteroid) within 2 FWHM;
  - gross-error screen: |O-C| <= 1.0" (for a numbered asteroid, a larger O-C means a contaminated or failed measurement,
    not the orbit). Don't use this screen on an object whose orbit is poorly known;
  - at most --max positions a night, spread evenly over the block;
  - an object is included only if every night given has >= 3 positions.
Uncertainties: rmsRA/rmsDec = max(formal error, scatter of that object's positions that night about their mean).

Fields: ADES 2022 PSV, mode CMO (CMOS), astCat/photCat Gaia3, band G (Gaia G, from aperture photometry against the plate
stars), notes K on stacked positions (track-and-stack along the motion; obsTime = the middle frame's mid-exposure),
exp = total exposure of the stack. Numbered asteroids only (permID).

Without a code (--code XXX, for an observatory-code request) the site goes in a comment line, so the file then holds your
coordinates: keep it out of git. Check the Minor Planet Center's current rules before you send anything.

Usage: python -I ades.py <night 1.json> [<night 2.json> ...] --frame <a light frame> --out <out.psv> --name "A. Observer"
         --design Refractor --aperture 0.14 --fratio 7.3 --filter L [--code XXX] [--max 5]
         [--source "Google Maps" --lat <deg> --lon <deg> --alt <m>]      (only for a code request)
Then validate with the IAU ADES tools (https://github.com/IAU-ADES/ADES-Master: psvtoxml.py, then valsubmit.py).
"""
import argparse, json, math, sys
import numpy as np
from astropy.io import fits
from astropy.time import Time

ap = argparse.ArgumentParser()
ap.add_argument('nights', nargs='+'); ap.add_argument('--frame', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--name', required=True); ap.add_argument('--source', default='')
for o in ('design', 'aperture', 'fratio', 'filter'): ap.add_argument('--' + o, required=True)
ap.add_argument('--max', type=int, default=5)
ap.add_argument('--code', default='XXX')  # your MPC code, or XXX for a code request
ap.add_argument('--lat', type=float); ap.add_argument('--lon', type=float); ap.add_argument('--alt', type=float)
a = ap.parse_args()
sys.stdout.reconfigure(encoding='utf-8')

if a.code == 'XXX' and not a.source: ap.error('--source (where the coordinates come from) is needed without a code')
nights = {str(i): json.load(open(f, encoding='utf-8')) for i, f in enumerate(a.nights, 1)}


def select(x):
    ok = [g for g in x['groups'] if g.get('ok')]
    fwhm = x['star_fwhm_px']*x['scale']
    keep, why = [], []
    for g in ok:
        if g['snr'] < 5: why.append((g['frames'], f"SNR {g['snr']:.1f}")); continue
        if g.get('near_star_arcsec') is not None and g['near_star_arcsec'] < 2*fwhm:
            why.append((g['frames'], f"star {g['near_star_arcsec']:.0f}\" away")); continue
        if math.hypot(g['oc_ra'], g['oc_dec']) > 1.0:
            why.append((g['frames'], f"O-C {math.hypot(g['oc_ra'], g['oc_dec']):.2f}\"")); continue
        keep.append(g)
    if len(keep) > a.max:
        idx = sorted(set(np.round(np.linspace(0, len(keep) - 1, a.max)).astype(int)))
        keep = [keep[i] for i in idx]
    # empirical scatter of all good positions that night (per axis), as a floor for the uncertainties
    oc = np.array([[g['oc_ra'], g['oc_dec']] for g in ok if math.hypot(g['oc_ra'], g['oc_dec']) <= 1.0])
    sd = oc.std(0) if len(oc) >= 3 else np.array([0.0, 0.0])
    return keep, why, sd, fwhm


def dms(v, width):
    v = abs(v); d = int(v); m = int((v - d)*60); s = ((v - d)*60 - m)*60
    if round(s, 1) >= 60: s = 0.0; m += 1
    if m >= 60: m = 0; d += 1
    return f"{d:0{width}d} {m:02d} {s:04.1f}"


h = fits.getheader(a.frame)
# The site line must match the request form exactly: give the form's values with --lat/--lon/--alt
# (decimal degrees, west longitude negative or east 0-360; metres above sea level). Otherwise the FITS keywords.
site = None
if a.code == 'XXX':
    lat = a.lat if a.lat is not None else h['SITELAT']
    lon_e = (a.lon if a.lon is not None else h['SITELONG']) % 360
    alt = a.alt if a.alt is not None else h['SITEELEV']
    site = f"Long. {dms(lon_e, 3)} E, Lat. {dms(lat, 2)} {'N' if lat >= 0 else 'S'}, Alt. {alt:.0f}m, {a.source}"

rows, report = [], []
objs = sorted(set.intersection(*map(set, nights.values())), key=lambda o: int(o))
included = []
for o in objs:
    sel = {n: select(nights[n][o]) for n in nights}
    counts = {n: len(sel[n][0]) for n in sel}
    report.append(f"{o:7} positions: " + ', '.join(f'night {n}: {c}' for n, c in counts.items())
                  + ('' if min(counts.values()) >= 3 else '  -> EXCLUDED (needs >= 3 on every night)'))
    for n in sel:
        for fr, why in sel[n][1]: report.append(f"          night {n} frames {fr[0]}-{fr[-1]} rejected: {why}")
    if min(counts.values()) < 3: continue
    included.append(o)
    for n in nights:
        keep, _, sd, fwhm = sel[n]
        x = nights[n][o]
        for g in keep:
            t = Time(g['mjd'], format='mjd', scale='utc'); t.precision = 2
            rms_ra = max(g['err_ra'], sd[0]); rms_dec = max(g['err_dec'], sd[1])
            snr = g['snr']
            rms_mag = math.hypot((g.get('zp_scatter') or 0.1)/math.sqrt(max(g.get('zp_n') or 1, 1)), 1.0857/snr)
            rows.append(dict(
                permID=o, mode='CMO', stn=a.code, obsTime=t.isot + 'Z',
                ra=f"{g['ra']:.6f}", dec=f"{g['dec']:+.6f}", rmsRA=f"{rms_ra:.2f}", rmsDec=f"{rms_dec:.2f}",
                astCat='Gaia3', mag=f"{g['mag_G']:.1f}" if g.get('mag_G') else '', rmsMag=f"{max(rms_mag, 0.05):.2f}" if g.get('mag_G') else '',
                band='G' if g.get('mag_G') else '', photCat='Gaia3' if g.get('mag_G') else '',
                logSNR=f"{math.log10(snr):.2f}", seeing=f"{fwhm:.1f}", exp=f"{x['exptime']*len(g['frames']):.0f}",
                rmsFit=f"{(g['plate']['rms_ra'] + g['plate']['rms_dec'])/2:.2f}", nStars=str(g['plate']['n']),
                notes='K' if len(g['frames']) > 1 else '',
                _oc=(g['oc_ra'], g['oc_dec']), _night=n, _frames=g['frames']))

if not rows: sys.exit('\n'.join(report) + '\nnothing to report')
rows.sort(key=lambda r: (int(r['permID']), r['obsTime']))
cols = ['permID', 'mode', 'stn', 'obsTime', 'ra', 'dec', 'rmsRA', 'rmsDec', 'astCat', 'mag', 'rmsMag', 'band', 'photCat',
        'logSNR', 'seeing', 'exp', 'rmsFit', 'nStars', 'notes']
w = {c: max(len(c), *(len(r[c]) for r in rows)) for c in cols}
hdr = [
    '# version=2022',
    '# observatory', f'! mpcCode {a.code}',
    '# submitter', f'! name {a.name}',
    '# observers', f'! name {a.name}',
    '# measurers', f'! name {a.name}',
    '# telescope', f'! design {a.design}', f'! aperture {a.aperture}', '! detector CMOS', f'! fRatio {a.fratio}', f'! filter {a.filter}',
    f"! arraySize {h['NAXIS1']}x{h['NAXIS2']}", f"! pixelScale {nights['1'][objs[0]]['scale']:.3f}",
    '# software', '! astrometry Custom Python (astropy/scipy) pipeline, local Gaia DR3 plates',
    '! fitOrder Linear or quadratic', '! photometry Aperture photometry against Gaia DR3 G',
    '# comment', *([f'! line {site}'] if a.code == 'XXX' else []),
    '! line Gaia DR3 stars with proper motions applied; no colour calibration, magnitudes in Gaia G',
    '! line Notes K: track-and-stack along the motion; obsTime is the middle frame mid-exposure',
]
with open(a.out, 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(hdr) + '\n')
    f.write('|'.join(c.ljust(w[c]) for c in cols) + '\n')
    for r in rows: f.write('|'.join(r[c].ljust(w[c]) for c in cols) + '\n')

print('\n'.join(report))
print(f"\n{len(included)} objects included: {', '.join(included)}; {len(rows)} positions")
print('per object/night: ' + ', '.join(f"{o}: " + '+'.join(str(sum(r['permID'] == o and r['_night'] == n for r in rows)) for n in nights) for o in included))
oc = np.array([r['_oc'] for r in rows])
print(f"O-C of the reported positions: RA mean {oc[:, 0].mean():+.2f}\" sd {oc[:, 0].std():.2f}\", Dec mean {oc[:, 1].mean():+.2f}\" sd {oc[:, 1].std():.2f}\", max |O-C| {np.hypot(*oc.T).max():.2f}\"")
print(f"wrote {a.out}")
print()
if a.code == 'XXX':
    print(f"site line: {site}")
    print(f"request form: latitude {dms(lat, 2)} {'N' if lat >= 0 else 'S'}, longitude {dms(lon_e, 3)} E, altitude {alt:.0f} m, source {a.source}")
