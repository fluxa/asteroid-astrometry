"""Plate-solve a frame that the usual solver fails on, by voting on its offset from a frame that did solve.

Every detected star is paired with every catalogue star; the true offset is the one most pairs agree on. The scale and
rotation come from the solved frame, so both must be from the same setup and on the same side of the pier.

Usage: python -I vote.py <workdir> <solved frame's json> <frame.fits> <gaia csv> <approx RA deg> <approx Dec deg>
Writes <workdir>/solve/<frame>.json in solve.js's format. The csv is gaia_fields.py's, covering the whole frame.
"""
import json, os, sys, numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import ndimage
S = sys.argv[1]; ref_json, frame, gaia_csv, seed_ra, seed_dec = sys.argv[2:7]
r = json.load(open(ref_json)); g = np.array(r['grid'])
wref = fit_wcs_from_points((g[:, 0]-0.5, g[:, 1]-0.5), SkyCoord(g[:, 2]*u.deg, g[:, 3]*u.deg), projection='TAN')
d = fits.getdata(frame).astype(np.float32); H, W = d.shape
w = WCS(naxis=2); w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crpix = [W/2+0.5, H/2+0.5]
w.wcs.crval = [float(seed_ra), float(seed_dec)]; w.wcs.cd = wref.wcs.cd if wref.wcs.has_cd() else wref.pixel_scale_matrix
SCALE = r['res']  # arcsec/px, from the solved frame
# detect stars
bkg = ndimage.median_filter(d[::8, ::8], 15); bkg = ndimage.zoom(bkg, 8, order=1)[:H, :W]
r_ = d - bkg; sig = 1.4826*np.median(np.abs(r_[::4, ::4]))
sm = ndimage.gaussian_filter(r_, 1.5)
lab, n = ndimage.label(sm > 6*sig)
cen = np.array(ndimage.center_of_mass(sm, lab, range(1, n+1)))
flux = ndimage.sum(r_, lab, range(1, n+1))
o = np.argsort(-flux)[:400]; det = cen[o][:, ::-1]  # (x, y)
allcat = np.genfromtxt(gaia_csv, delimiter=',', names=True); allcat = np.c_[allcat['ra'], allcat['dec'], allcat['G']]
cat = allcat[np.argsort(allcat[:, 2])][:600]
cx, cy = w.world_to_pixel(SkyCoord(cat[:, 0]*u.deg, cat[:, 1]*u.deg))
cp = np.c_[cx, cy]
dx = (det[:, None, 0] - cp[None, :, 0]).ravel(); dy = (det[:, None, 1] - cp[None, :, 1]).ravel()
m = (abs(dx) < 3000) & (abs(dy) < 3000)
h, xe, ye = np.histogram2d(dx[m], dy[m], bins=600, range=[[-3000, 3000], [-3000, 3000]])
i, j = np.unravel_index(np.argmax(h), h.shape)
print(f"detections={n} used={len(det)} catalog={len(cp)}  peak votes={h[i, j]:.0f} (median bin {np.median(h):.1f}, 2nd max {np.sort(h.ravel())[-2]:.0f})")
ox, oy = (xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2
print(f"offset of frame vs seed: dx={ox:.0f}px dy={oy:.0f}px = {np.hypot(ox, oy)*SCALE/60:.1f} arcmin")
# refine: match all detections to catalog with the found offset, fit TAN-SIP, iterate
from scipy.spatial import cKDTree
detall = cen[:, ::-1]
cat = allcat
sky = SkyCoord(cat[:, 0]*u.deg, cat[:, 1]*u.deg)
pred = np.c_[w.world_to_pixel(sky)] + [ox, oy]
wfit, tol = None, 6.0
for it in range(4):
    if wfit is not None:
        pred = np.c_[wfit.world_to_pixel(sky)]
    tree = cKDTree(detall); dist, idx = tree.query(pred, distance_upper_bound=tol)
    ok = np.isfinite(dist) & (pred[:, 0] > 0) & (pred[:, 0] < W) & (pred[:, 1] > 0) & (pred[:, 1] < H)
    wfit = fit_wcs_from_points((detall[idx[ok], 0], detall[idx[ok], 1]), sky[ok], projection='TAN', sip_degree=3)
    res = np.c_[wfit.world_to_pixel(sky[ok])] - detall[idx[ok]]
    rms = np.sqrt(np.mean(np.sum(res**2, 1))); tol = max(2.0, 4*rms)
    print(f"iter {it}: matched {ok.sum()}  rms {rms:.3f}px ({rms*SCALE:.3f}\")")
grid = []
for jj in range(17):
    for ii in range(25):
        x, y = ii*W/24, jj*H/16
        c = wfit.pixel_to_world(x-0.5, y-0.5)
        grid.append([x, y, c.ra.deg, c.dec.deg])
out = dict(file=frame.replace(chr(92), '/'), ok=True, w=W, h=H, catalog='Gaia DR3 (vote.py)', res=float(np.sqrt(abs(np.linalg.det(wfit.pixel_scale_matrix)))*3600),
           grid=grid, seed=dict(ra=float(seed_ra), dec=float(seed_dec)), python_fit_rms_px=float(rms), python_matched=int(ok.sum()))
json.dump(out, open(os.path.join(S, 'solve', os.path.basename(frame).replace('.fits', '.json')), 'w'))
print('written', out['res'])
