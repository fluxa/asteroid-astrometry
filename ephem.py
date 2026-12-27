"""Predicted position of the asteroid in every frame, from JPL Horizons.

Horizons is asked for the position seen from the centre of the Earth, so only the object and the times leave your
computer. The shift for your own site is worked out locally from the FITS SITELAT/SITELONG/SITEELEV keywords.
The output holds both positions, from which your site can be worked out: keep it private if your site is.

Usage: python -I ephem.py <data root> <out ephem.json> <night folder, YYYY-MM-DD>
Expects <data root>/<object number>/<night>/LIGHT/*.fits, with OBJECT set to the asteroid's number.
"""
import glob, os, re, sys, json, urllib.parse, urllib.request
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers
import astropy.units as u
from astropy.coordinates import EarthLocation
iers.conf.auto_download = False
root, out = sys.argv[1], sys.argv[2]
night = sys.argv[3]
frames = {}
for f in sorted(glob.glob(os.path.join(root, '*', night, 'LIGHT', '*.fits'))):
    h = fits.getheader(f)
    frames.setdefault(h['OBJECT'], []).append((f.replace(chr(92), '/'), h['MJD-AVG'], h['SITELAT'], h['SITELONG'], h['SITEELEV']))
res = {}
for obj, fl in frames.items():
    if not re.fullmatch(r'[0-9]+', str(obj)): sys.exit(f'OBJECT must be the asteroid\'s number, not {obj!r}')
    jds = [m + 2400000.5 for _, m, *_ in fl]
    q = {"format": "json", "COMMAND": f"'{obj};'", "OBJ_DATA": "NO", "MAKE_EPHEM": "YES", "EPHEM_TYPE": "OBSERVER",
         "CENTER": "'500@399'", "TLIST": " ".join(f"'{j:.7f}'" for j in jds), "TLIST_TYPE": "JD", "TIME_TYPE": "UT",
         "QUANTITIES": "'1,3,9,20'", "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES", "EXTRA_PREC": "YES"}
    r = json.load(urllib.request.urlopen("https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(q), timeout=120))
    body = r["result"].split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    assert len(body) == len(fl), (obj, len(body), len(fl))
    for (f, mjd, lat, lon, el), line in zip(fl, body):
        c = [x.strip() for x in line.split(",")]
        ra, dec = float(c[3]), float(c[4])
        dra, ddec = float(c[5]), float(c[6])   # "/h (dRA*cosD), "/h
        V = float(c[7]) if c[7] not in ('n.a.', '') else None
        delta = float(c[9])
        t = Time(mjd, format='mjd', scale='utc')
        loc = EarthLocation.from_geodetic(lon*u.deg, lat*u.deg, el*u.m)
        p, _ = loc.get_gcrs_posvel(t)
        robs = p.xyz.to(u.au).value
        a, d = np.radians(ra), np.radians(dec)
        v = delta*np.array([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)]) - robs
        tra = np.degrees(np.arctan2(v[1], v[0])) % 360; tdec = np.degrees(np.arcsin(v[2]/np.linalg.norm(v)))
        res[f] = dict(obj=obj, mjd=mjd, ra_geo=ra, dec_geo=dec, ra=tra, dec=tdec, rate_ra=dra, rate_dec=ddec, V=V, delta=delta,
                      parallax_arcsec=float(np.hypot((tra-ra)*np.cos(d), tdec-dec)*3600))
    x = res[fl[len(fl)//2][0]]
    print(f"{obj:7} n={len(fl):2} V={x['V']} delta={x['delta']:.4f}au rate={np.hypot(x['rate_ra'], x['rate_dec']):6.1f}\"/h parallax={x['parallax_arcsec']:.1f}\"")
json.dump(res, open(out, 'w'), indent=0)
