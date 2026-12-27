"""Shift-and-add along the predicted motion, for objects too faint to see in single frames (bad seeing).

Same registration and star removal as measure.py's first version (WCS from the middle-frame solve, drift by phase correlation,
median of the registered block subtracted). Then each frame's residual is shifted so the asteroid's predicted
position lands on its middle-frame position, and the residuals are averaged: all frames (detection) and
consecutive groups of G frames (the positions to measure). The smoothing kernel is matched to the night's
star size (smooth= px Gaussian sigma, about FWHM/2.355).

The star template is the median of the registered frames with the asteroid's predicted position masked in each
frame (mask= px radius). Without the mask a slow mover with big stars sits in most frames at the same spot and
the median subtracts part of it (on one of our nights: 1.3 px/frame against an 11 px FWHM).

Usage: python -I stack.py <workdir with ephem.json, solve/, cut/> [g=3] [smooth=3.0] [mask=15] [tag=] [objects...]
Writes <workdir>/stack<tag>.json, <workdir>/cut/<obj>_stack<tag>.png and the unsmoothed stacks <obj>_stack<tag>.npz.
"""
import glob, json, os, sys
import numpy as np
from astropy.io import fits
from astropy.wcs.utils import fit_wcs_from_points
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import ndimage
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

S = sys.argv[1]
opt = dict(g='3', smooth='3.0', mask='15', tag='')
opt.update(a.split('=', 1) for a in sys.argv[2:] if '=' in a)
G, SM, MASK, TAG = int(opt['g']), float(opt['smooth']), float(opt['mask']), opt['tag']
only = [a for a in sys.argv[2:] if '=' not in a]
eph = json.load(open(os.path.join(S, 'ephem.json')))
PAD = 140
os.makedirs(os.path.join(S, 'cut'), exist_ok=True)


def xcorr_shift(a, b):
    """shift s such that b(x) ~ a(x - s). Plain (not phase) correlation of smoothed, star-clipped images.
    Phase correlation whitens the spectrum, and on uncalibrated frames with blurry stars it then locks onto the
    sensor's fixed pattern (hot pixels, column defects) and returns a zero shift: on one of our nights four
    frames of a block were off by 2-5 px. Plain correlation is dominated by the bright stars; the 3x3 median removes hot pixels and
    the high-pass (minus a ~32 px blur) the sky gradient, which otherwise pulls the shift towards zero."""
    def prep(im):
        im = ndimage.median_filter(im, 3)
        im = ndimage.gaussian_filter(im, 2.0) - ndimage.gaussian_filter(im[::4, ::4], 8.0).repeat(4, 0).repeat(4, 1)[:im.shape[0], :im.shape[1]]
        return np.clip(im, 0, np.percentile(im, 99.9))
    a, b = prep(a), prep(b)
    c = np.fft.ifft2(np.fft.fft2(a).conj() * np.fft.fft2(b)).real
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    def par(cm, c0, cp): d = cm - 2*c0 + cp; return 0 if d == 0 else 0.5*(cm - cp)/d
    sy = iy + par(c[iy-1, ix], c[iy, ix], c[(iy+1) % c.shape[0], ix]); sx = ix + par(c[iy, ix-1], c[iy, ix], c[iy, (ix+1) % c.shape[1]])
    if sy > c.shape[0]/2: sy -= c.shape[0]
    if sx > c.shape[1]/2: sx -= c.shape[1]
    return sx, sy


def measure(img, px, py, rad=10):
    """Peak near (px, py) in a smoothed, noise-normalised image: SNR and centroid offset in px."""
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    m = (xx - px)**2 + (yy - py)**2 < rad**2
    iy, ix = np.unravel_index(np.argmax(np.where(m, img, -np.inf)), img.shape)
    h = int(round(2*SM)) + 2
    sl = (slice(max(iy-h, 0), iy+h+1), slice(max(ix-h, 0), ix+h+1)); sub = np.clip(img[sl], 0, None)
    cy, cx = ndimage.center_of_mass(sub); cy += sl[0].start; cx += sl[1].start
    return float(img[iy, ix]), float(cx - px), float(cy - py)


def norm(r):
    r = ndimage.gaussian_filter(r, SM)
    core = r[PAD//2:-PAD//2, PAD//2:-PAD//2]
    return r / (1.4826*np.median(np.abs(core - np.median(core))))


results = {}
for js in sorted(glob.glob(os.path.join(S, 'solve', '*.json'))):
    rec = json.load(open(js)); f = rec['file']; obj = eph[f]['obj']; SCALE = rec['res']  # arcsec/px
    if only and obj not in only: continue
    g = np.array(rec['grid'])
    w = fit_wcs_from_points((g[:, 0]-0.5, g[:, 1]-0.5), SkyCoord(g[:, 2]*u.deg, g[:, 3]*u.deg), projection='TAN', sip_degree=3)
    files = sorted(k for k, v in eph.items() if v['obj'] == obj)
    imid = files.index(f)
    preds = np.array([[float(q) for q in w.world_to_pixel(SkyCoord(eph[k]['ra']*u.deg, eph[k]['dec']*u.deg))] for k in files])
    lo = np.floor(preds.min(0) - PAD).astype(int); hi = np.ceil(preds.max(0) + PAD).astype(int)
    (x0, y0), (x1, y1) = lo, hi
    cube = []
    for k in files:
        with fits.open(k, memmap=True, do_not_scale_image_data=True) as hd:
            cube.append(hd[0].section[y0:y1, x0:x1].astype(np.float32) + hd[0].header.get('BZERO', 0))
    cx, cy = preds.mean(0).astype(int); B = 768
    bx0, by0 = max(cx - B, 0), max(cy - B, 0)
    big = []
    for k in files:
        with fits.open(k, memmap=True, do_not_scale_image_data=True) as hd:
            big.append(hd[0].section[by0:by0+2*B, bx0:bx0+2*B].astype(np.float32))
    shifts = np.array([xcorr_shift(big[imid], b) for b in big])
    del big
    reg = np.array([ndimage.shift(c, (-s[1], -s[0]), order=1, mode='nearest') for c, s in zip(cube, shifts)])
    reg -= np.median(reg.reshape(len(reg), -1), 1)[:, None, None]       # sky level per frame
    if MASK > 0:                                                          # star removal, asteroid masked
        yy, xx = np.mgrid[0:reg.shape[1], 0:reg.shape[2]]
        regm = reg.copy()
        for i in range(len(files)):
            px, py = preds[i] - [x0, y0]
            regm[i][(xx - px)**2 + (yy - py)**2 < MASK**2] = np.nan
        tmpl = np.nanmedian(regm, 0); del regm
        tmpl = np.where(np.isfinite(tmpl), tmpl, np.median(reg, 0))
    else:
        tmpl = np.median(reg, 0)
    res = reg - tmpl
    pm = preds[imid] - [x0, y0]
    # shift each residual so the object's predicted position lands on pm (asteroid rest frame)
    mov = np.array([ndimage.shift(r, ((preds[imid]-preds[i])[1], (preds[imid]-preds[i])[0]), order=1, mode='constant')
                    for i, r in enumerate(res)])
    full = norm(np.mean(mov, 0))
    snr_full, dx, dy = measure(full, *pm)
    single = [measure(norm(r), *(preds[i] - [x0, y0])) for i, r in enumerate(res)]
    groups = []
    for a in range(0, len(files) - G + 1, G):
        idx = list(range(a, a + G))
        s, gx, gy = measure(norm(np.mean(mov[idx], 0)), *pm)
        groups.append(dict(frames=idx, snr=s, dx=gx, dy=gy, off_arcsec=float(np.hypot(gx, gy)*SCALE)))
    results[obj] = dict(n=len(files), V=eph[f]['V'], smooth_px=SM, mask_px=MASK, group=G,
                        full=dict(snr=snr_full, dx=dx, dy=dy, off_arcsec=float(np.hypot(dx, dy)*SCALE)),
                        single_snr_med=float(np.median([s[0] for s in single])),
                        single_n5=int(sum(s[0] > 5 for s in single)), groups=groups)
    gs = ' '.join(f"{q['snr']:4.1f}/{q['off_arcsec']:.1f}\"" for q in groups)
    print(f"{obj:7} V={eph[f]['V']:5.2f}  single: median SNR {results[obj]['single_snr_med']:4.1f}, {results[obj]['single_n5']:2}/{len(files)} >5"
          f"   all-{len(files)} stack: SNR {snr_full:5.1f} off {np.hypot(dx, dy)*SCALE:.2f}\"   {G}-frame stacks SNR/off: {gs}")
    # montage: full stack, then each group stack; red circle = prediction (10 px search radius)
    n = 1 + len(groups)
    fig, ax = plt.subplots(1, n, figsize=(3.2*n, 3.4))
    cut = lambda im: im[int(pm[1])-60:int(pm[1])+60, int(pm[0])-60:int(pm[0])+60]
    ims = [(full, f'{obj} all {len(files)}  SNR {snr_full:.0f}')] + \
          [(norm(np.mean(mov[q['frames']], 0)), f"frames {q['frames'][0]}-{q['frames'][-1]}  SNR {q['snr']:.0f}") for q in groups]
    for a, (im, t) in zip(np.atleast_1d(ax), ims):
        a.imshow(cut(im), cmap='gray', vmin=-3, vmax=8); a.plot(60, 60, 'o', mfc='none', mec='r', ms=22, mew=0.8)
        a.set_title(t, fontsize=9); a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(os.path.join(S, 'cut', f'{obj}_stack{TAG}.png'), dpi=60); plt.close()
    # unsmoothed stacks around the predicted middle-frame position, for PSF fitting (pm is at [60, 60])
    raw = lambda im: im[int(pm[1])-60:int(pm[1])+60, int(pm[0])-60:int(pm[0])+60]
    np.savez_compressed(os.path.join(S, 'cut', f'{obj}_stack{TAG}.npz'), full=raw(np.mean(mov, 0)),
                        groups=np.array([raw(np.mean(mov[q['frames']], 0)) for q in groups]),
                        offset=np.array([pm[0] - int(pm[0]), pm[1] - int(pm[1])]))
json.dump(results, open(os.path.join(S, f'stack{TAG}.json'), 'w'), indent=1)
