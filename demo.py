"""Make a small invented night, measure it with these scripts and compare with the known answer.

Nothing here is a real observation: the stars, the asteroid (9999999) and the site are made up. The asteroid is put 0.4"
away from its "prediction", so a good result shows that the scripts measure the frames and don't copy the prediction.

Usage: python demo.py <an empty folder>      (about a minute; needs no internet and no PixInsight)
"""
import json, os, subprocess, sys
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u

OUT = os.path.abspath(sys.argv[1]); HERE = os.path.dirname(os.path.abspath(__file__))
OBJ, NIGHT = '9999999', '2030-01-01'
W, H, SCALE, FWHM, N = 1800, 1700, 0.8, 4.5, 13
OFF_RA, OFF_DEC = 0.32, -0.24        # true minus predicted, arcsec (0.4" in all)
rng = np.random.default_rng(7)
if os.path.isdir(OUT) and os.listdir(OUT): sys.exit(f'{OUT} is not empty')
work = f'{OUT}/work'
for d in (f'{OUT}/{OBJ}/{NIGHT}/LIGHT', f'{OUT}/{NIGHT}/FLAT', f'{OUT}/{NIGHT}/DARK', f'{work}/solve', f'{work}/gaia'): os.makedirs(d)

w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crpix = [W/2, H/2]; w.wcs.crval = [120.0, -20.0]
r = np.radians(12); s = SCALE/3600
w.wcs.cd = [[-s*np.cos(r), s*np.sin(r)], [s*np.sin(r), s*np.cos(r)]]
mjd0 = 62502.1
n = 500
sx, sy = rng.uniform(5, W - 5, n), rng.uniform(5, H - 5, n); G = np.clip(17.5 - rng.exponential(1.8, n), 10.5, 17.5)
sky = w.pixel_to_world(sx, sy)
with open(f'{work}/gaia/n1_{OBJ}.csv', 'w') as f:
    f.write('ra,dec,plx,pmra,pmdec,G,BP,RP,flags\n')
    for c, g in zip(sky, G): f.write(f'{c.ra.deg:.9f},{c.dec.deg:.9f},0,0,0,{g:.3f},{g:.3f},{g:.3f},0\n')

yy, xx = np.mgrid[0:H, 0:W]; sig = FWHM/2.355
vign = 1 - 0.15*((xx - W/2)**2 + (yy - H/2)**2)/((W/2)**2 + (H/2)**2)
flux = lambda mag: 1.2e5*10**(-0.4*(mag - 14))
def add(im, x, y, fl):
    a, b = int(x), int(y); sl = (slice(max(b - 16, 0), b + 17), slice(max(a - 16, 0), a + 17))
    im[sl] += fl/(2*np.pi*sig**2)*np.exp(-((xx[sl] - x)**2 + (yy[sl] - y)**2)/(2*sig**2))
def save(path, im, **k):
    hd = fits.Header({**k, 'CCD-TEMP': -10.0, 'PIERSIDE': 'pierEast'})
    fits.writeto(path, np.clip(im, 0, 65535).astype(np.uint16), hd)
for i in range(7):
    save(f'{OUT}/{NIGHT}/DARK/dark_{i}.fits', rng.normal(500, 6, (H, W)), EXPTIME=60.0)
    save(f'{OUT}/{NIGHT}/DARK/darkflat_{i}.fits', rng.normal(500, 5, (H, W)), EXPTIME=2.0)
    save(f'{OUT}/{NIGHT}/FLAT/flat_{i}.fits', 500 + rng.poisson(25000*vign), EXPTIME=2.0)

eph, truth, cosd = {}, {}, np.cos(np.radians(-20.0))
for i in range(N):
    mjd = mjd0 + i*63/86400; hours = i*63/3600
    ra, dec = 120.0 + 70*hours/3600/cosd, -20.0 + 55*hours/3600
    ta, td = ra + OFF_RA/3600/cosd, dec + OFF_DEC/3600
    dx, dy = rng.uniform(-6, 6, 2)      # the mount drifts a little
    im = np.full((H, W), 900.0)
    for x, y, g in zip(sx, sy, G): add(im, x + dx, y + dy, flux(g))
    for t in np.linspace(-0.5, 0.5, 7):  # the asteroid moves during the exposure
        x, y = w.world_to_pixel(SkyCoord((ta + 70*t/60/3600/cosd)*u.deg, (td + 55*t/60/3600)*u.deg)); add(im, x + dx, y + dy, flux(16.8)/7)
    f = f'{OUT}/{OBJ}/{NIGHT}/LIGHT/frame_{i:04d}.fits'.replace('\\', '/')
    save(f, 500 + rng.poisson(im*vign) + rng.normal(0, 4, (H, W)), EXPTIME=60.0, OBJECT=OBJ)
    if i == N//2: mid, shift = f, (dx, dy)
    eph[f] = dict(obj=OBJ, mjd=mjd, ra=ra, dec=dec, rate_ra=70.0, rate_dec=55.0, V=16.8); truth[round(mjd, 7)] = (ta, td)
json.dump(eph, open(f'{work}/ephem.json', 'w'))
grid = []                               # what solve.js writes: image position (pixel corner = 0) -> sky
for y in np.linspace(0, H, 17):
    for x in np.linspace(0, W, 25):
        c = w.pixel_to_world(x - 0.5 - shift[0], y - 0.5 - shift[1]); grid.append([x, y, c.ra.deg, c.dec.deg])
json.dump(dict(file=mid, ok=True, w=W, h=H, res=SCALE, grid=grid), open(f'{work}/solve/frame_mid.json', 'w'))

def run(*a): print('\n$', os.path.basename(a[0]), flush=True); subprocess.run([sys.executable, '-I', os.path.join(HERE, a[0]), *a[1:]], check=True)
run('masters.py', OUT, NIGHT, f'{work}/masters')
run('stack.py', work)
run('measure.py', work, f'{work}/masters', f'{work}/gaia/n1_', f'{work}/n1.json')
run('ades.py', f'{work}/n1.json', '--frame', mid, '--out', f'{work}/demo.psv', '--name', 'A. Observer', '--code', 'XXX', '--source', 'invented',
    '--lat', '0', '--lon', '0', '--alt', '0', '--design', 'Refractor', '--aperture', '0.14', '--fratio', '7', '--filter', 'L')

e, err = [], []
for g in json.load(open(f'{work}/n1.json'))[OBJ]['groups']:
    ta, td = truth[round(g['mjd'], 7)]; e.append([(g['ra'] - ta)*cosd*3600, (g['dec'] - td)*3600]); err.append([g['err_ra'], g['err_dec']])
e = np.array(e); rms, mean, err = np.sqrt(np.mean(e**2, 0)), e.mean(0), np.median(err, 0)
print(f'\n{len(e)} positions against the true place: scatter {rms[0]:.3f}" in RA, {rms[1]:.3f}" in Dec (the scripts claim {err[0]:.3f}", {err[1]:.3f}")')
print(f'mean error {mean[0]:+.3f}" in RA, {mean[1]:+.3f}" in Dec; the prediction was wrong by {OFF_RA:+.2f}", {OFF_DEC:+.2f}"')
# good = the claimed errors are honest (within a factor 1.6) and the mean is within 3 standard errors of the truth
ok = len(e) == N and (rms < 1.6*err).all() and (np.abs(mean) < 3*err/np.sqrt(N)).all()
print('OK' if ok else 'PROBLEM: the measurements are off')
sys.exit(not ok)
