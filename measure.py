"""Astrometry and photometry of the asteroids: one position per frame or per short track-and-stack group.

For each object (one block of frames on one night):
  1. Calibrate a cut-out of every frame: (raw - dark) / flat (masters.py).
  2. Register all frames to the block's middle frame: plain correlation for the coarse shift, then the median shift
     of fitted Gaia stars.
  3. Star template: median of the registered frames with the asteroid's predicted position masked in each frame
     (radius 1.5 FWHM); valid only where >= 3 frames remain. Groups whose asteroid lies on invalid template pixels
     (slow movers) are measured on the un-subtracted stack ('direct'; check near_star_arcsec for contamination).
     Subtracted per frame after PSF matching: Gaussian blur of the sharper of frame and template to the other's
     star width, and the template scaled to the frame's star flux.
  4. Group size G from the single-frame SNR (1 if >= 20, 3 if >= 6, else 5; override with g_<obj>=N). Groups are consecutive frames;
     the group's time is the middle frame's mid-exposure (MJD-AVG).
  5. Per group:
     - plate: Gaia DR3 stars (local catalogue dump, propagated with proper motion to the group's time) fitted with a
       Gaussian in the mean of the group's registered frames; standard coordinates about the predicted position,
       linear plate (6 constants) or quadratic when there are >= 40 stars, 3-sigma clipping;
     - asteroid: the star-subtracted frames shifted along the predicted motion onto the group's middle frame
       (only the motion rate comes from the ephemeris) and averaged; fitted with the stars' profile (width fixed to
       the stars', stretched along the motion by the trail; a free-width fit wanders at low SNR); plate -> RA/Dec;
     - magnitude: aperture photometry against the Gaia G of the plate stars (the band is Gaia G);
     - O-C against the topocentric ephemeris (ephem.py) at the group's time: a check only.
Positions are astrometric ICRS (Gaia frame). Uncertainties: centroid (fit covariance) and plate (RMS/sqrt(n)) in
quadrature, per axis.

Usage: python -I measure.py <workdir: ephem.json, solve/> <masters dir> <gaia csv prefix> <out.json> [objects...]
         [g_<obj>=N] [half=700]
Writes <out.json> and a cut-out of each group's asteroid stack to <out dir>/cut/<night tag>_<obj>.png.
"""
import glob, json, os, sys
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs.utils import fit_wcs_from_points
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy import ndimage
from scipy.optimize import least_squares
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

S, MAST, GAIA, OUT = sys.argv[1:5]
opts = dict(a.split('=', 1) for a in sys.argv[5:] if '=' in a)
only = [a for a in sys.argv[5:] if '=' not in a]
HALF = int(opts.get('half', 700))
TAG = os.path.basename(GAIA).rstrip('_')
eph = json.load(open(os.path.join(S, 'ephem.json')))
dark = fits.getdata(os.path.join(MAST, 'dark.fits')).astype(np.float32)
flat = fits.getdata(os.path.join(MAST, 'flat.fits')).astype(np.float32)
os.makedirs(os.path.join(os.path.dirname(OUT), 'cut'), exist_ok=True)


def xcorr_shift(a, b):
    """Shift s with b(x) ~ a(x - s): plain correlation of median-filtered, smoothed, high-passed images (as stack.py)."""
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
    return np.array([sx, sy])


def gfit(im, x, y, R=12, s0=3.0):
    """Circular Gaussian + constant fitted within R px of (x, y). Returns (amp, x, y, sigma, bg), (ex, ey) or None."""
    x0, y0 = int(round(x)) - R - 8, int(round(y)) - R - 8
    if x0 < 0 or y0 < 0 or x0 + 2*R + 17 > im.shape[1] or y0 + 2*R + 17 > im.shape[0]: return None
    sub = im[y0:y0 + 2*R + 17, x0:x0 + 2*R + 17]
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]; cx, cy = x - x0, y - y0
    m = (xx - cx)**2 + (yy - cy)**2 < R**2
    bg = np.median(sub[~m])
    f = lambda p: (p[0]*np.exp(-((xx - p[1])**2 + (yy - p[2])**2)/(2*p[3]**2)) + p[4] - sub)[m]
    try:
        r = least_squares(f, [max(sub[m].max() - bg, 1.0), cx, cy, s0, bg])
    except Exception:
        return None
    p = r.x
    if not (0.7 < p[3] < 3*R) or p[0] <= 0 or np.hypot(p[1] - cx, p[2] - cy) > R/2: return None
    cov = np.linalg.pinv(r.jac.T @ r.jac) * np.sum(r.fun**2) / max(m.sum() - 5, 1)
    return (p[0], p[1] + x0, p[2] + y0, p[3], p[4]), (np.sqrt(cov[1, 1]), np.sqrt(cov[2, 2]))


def pfit(im, x, y, sig, trail, ang, R):
    """Fixed-shape fit for the asteroid: the stars' Gaussian (sigma sig) stretched along the motion (angle ang) by the
    trail (a line of `trail` px convolved with the PSF, approximated by sigma_along^2 = sig^2 + trail^2/12).
    Free: amplitude, x, y, background. Returns (amp, x, y, bg), (ex, ey) or None."""
    x0, y0 = int(round(x)) - R - 8, int(round(y)) - R - 8
    if x0 < 0 or y0 < 0 or x0 + 2*R + 17 > im.shape[1] or y0 + 2*R + 17 > im.shape[0]: return None
    sub = im[y0:y0 + 2*R + 17, x0:x0 + 2*R + 17]
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]; cx, cy = x - x0, y - y0
    m = (xx - cx)**2 + (yy - cy)**2 < R**2
    sa2, sc2 = sig**2 + trail**2/12, sig**2; ca, sa = np.cos(ang), np.sin(ang)
    def model(p):
        dx, dy = xx - p[1], yy - p[2]; u_, v_ = dx*ca + dy*sa, -dx*sa + dy*ca
        return p[0]*np.exp(-0.5*(u_**2/sa2 + v_**2/sc2)) + p[3]
    f = lambda p: (model(p) - sub)[m]
    bg = np.median(sub[~m])
    r = least_squares(f, [max(sub[m].max() - bg, 1.0), cx, cy, bg])
    p = r.x
    if p[0] <= 0 or np.hypot(p[1] - cx, p[2] - cy) > R/2: return None
    cov = np.linalg.pinv(r.jac.T @ r.jac) * np.sum(r.fun**2) / max(m.sum() - 4, 1)
    return (p[0], p[1] + x0, p[2] + y0, p[3]), (np.sqrt(cov[1, 1]), np.sqrt(cov[2, 2]))


def std_coords(ra, dec, ra0, dec0):
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec)*np.sin(dec0) + np.cos(dec)*np.cos(dec0)*np.cos(ra - ra0)
    return (np.cos(dec)*np.sin(ra - ra0)/c, (np.sin(dec)*np.cos(dec0) - np.cos(dec)*np.sin(dec0)*np.cos(ra - ra0))/c)


def from_std(xi, eta, ra0, dec0):
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    rho = np.hypot(xi, eta); c = np.arctan(rho)
    dec = np.arcsin(np.cos(c)*np.sin(dec0) + (eta*np.sin(c)*np.cos(dec0)/rho if rho else 0))
    ra = ra0 + np.arctan2(xi*np.sin(c), rho*np.cos(dec0)*np.cos(c) - eta*np.sin(dec0)*np.sin(c))
    return np.degrees(ra) % 360, np.degrees(dec)


def design(x, y, quad):
    cols = [x, y, np.ones_like(x)] + ([x*x, x*y, y*y] if quad else [])
    return np.array(cols).T


def aperture(im, x, y, r, rin, rout):
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]]; d = np.hypot(xx - x, yy - y)
    ann = im[(d > rin) & (d < rout)]
    return float(np.sum(im[d < r] - np.median(ann)))


results = {}
solves = {json.load(open(j))['file']: json.load(open(j)) for j in glob.glob(os.path.join(S, 'solve', '*.json'))}
for fmid, rec in sorted(solves.items(), key=lambda kv: eph[kv[0]]['mjd']):
    obj = eph[fmid]['obj']
    if only and obj not in only: continue
    files = sorted(k for k, v in eph.items() if v['obj'] == obj)
    pier = {k: fits.getheader(k)['PIERSIDE'] for k in files}
    other_pier = [k for k in files if pier[k] != pier[fmid]]           # e.g. frames before a meridian flip
    files = [k for k in files if pier[k] == pier[fmid]]; imid = files.index(fmid); N = len(files)
    g = np.array(rec['grid'])
    w = fit_wcs_from_points((g[:, 0] - 0.5, g[:, 1] - 0.5), SkyCoord(g[:, 2]*u.deg, g[:, 3]*u.deg), projection='TAN', sip_degree=3)
    preds = np.array([[float(q) for q in w.world_to_pixel(SkyCoord(eph[k]['ra']*u.deg, eph[k]['dec']*u.deg))] for k in files])
    H, W = dark.shape
    cx, cy = preds.mean(0).astype(int)
    X0, Y0 = max(cx - HALF - 100, 0), max(cy - HALF - 100, 0); X1, Y1 = min(cx + HALF + 100, W), min(cy + HALF + 100, H)
    cube, hdrs = [], []
    for k in files:
        with fits.open(k, memmap=True, do_not_scale_image_data=True) as hd:
            raw = hd[0].section[Y0:Y1, X0:X1].astype(np.float32) + hd[0].header.get('BZERO', 0)
            hdrs.append(dict(hd[0].header))
        cube.append((raw - dark[Y0:Y1, X0:X1]) / flat[Y0:Y1, X0:X1])
    cube = np.array(cube); rawpeak_ok = lambda im, x, y: im[int(y), int(x)] < 50000
    # Gaia, propagated to the middle of the block (stars for registration) -- pixel positions in the middle frame
    cat = np.genfromtxt(f'{GAIA}{obj}.csv', delimiter=',', names=True)
    def gaia_at(mjd):
        dt = (mjd - Time(2016.0, format='jyear').mjd) / 365.25
        dec = cat['dec'] + np.nan_to_num(cat['pmdec'])*dt/3.6e6
        ra = cat['ra'] + np.nan_to_num(cat['pmra'])*dt/3.6e6/np.cos(np.radians(cat['dec']))
        return ra, dec
    ra_m, dec_m = gaia_at(eph[fmid]['mjd'])
    gx, gy = [np.array(q) - o for q, o in zip(w.world_to_pixel(SkyCoord(ra_m*u.deg, dec_m*u.deg)), (X0, Y0))]
    inside = (gx > 60) & (gx < X1 - X0 - 60) & (gy > 60) & (gy < Y1 - Y0 - 60)
    # isolated: no other catalogue star within 20 px that is less than 3 mag fainter
    iso = np.array([not np.any((np.hypot(gx - gx[i], gy - gy[i]) < 20) & (np.arange(len(gx)) != i) & (cat['G'] < cat['G'][i] + 3))
                    for i in range(len(gx))])
    # registration: coarse by correlation, refined by fitted bright stars
    ref = cube[imid]; bright = np.where(inside & iso & (cat['G'] > 11) & (cat['G'] < 15))[0][:60]
    pos_ref = {}
    for i in bright:
        r_ = gfit(ref, gx[i], gy[i])
        if r_ and rawpeak_ok(ref, r_[0][1], r_[0][2]): pos_ref[i] = np.array(r_[0][1:3])
    sig_star = np.median([gfit(ref, *pos_ref[i])[0][3] for i in list(pos_ref)[:30]])
    shifts = []
    for f_i, im in enumerate(cube):
        s = xcorr_shift(ref, im) if f_i != imid else np.zeros(2)
        d = [r_[0][1:3] - pos_ref[i] for i in pos_ref for r_ in [gfit(im, *(pos_ref[i] + s), s0=sig_star)] if r_]
        shifts.append(np.median(d, 0) if len(d) >= 5 else s)
    shifts = np.array(shifts)
    reg = np.array([ndimage.shift(c, (-s[1], -s[0]), order=3, mode='nearest') for c, s in zip(cube, shifts)])
    del cube
    reg -= np.median(reg.reshape(N, -1), 1)[:, None, None]
    P = preds - [X0, Y0]
    # trailed frames (e.g. the first one after a slew, while the mount settles): star elongation from moments
    def elong(im):
        e = []
        for (x, y) in list(pos_ref.values())[:30]:
            st = np.clip(im[int(y)-12:int(y)+13, int(x)-12:int(x)+13], 0, None); t = st.sum()
            if t <= 0: continue
            yy_, xx_ = np.mgrid[-12:13, -12:13]; my, mx = (st*yy_).sum()/t, (st*xx_).sum()/t
            c = np.array([[(st*(xx_-mx)**2).sum(), (st*(xx_-mx)*(yy_-my)).sum()], [0, (st*(yy_-my)**2).sum()]])/t; c[1, 0] = c[0, 1]
            ev = np.linalg.eigvalsh(c); e.append(np.sqrt(ev[1]/max(ev[0], 1e-6)))
        return float(np.median(e))
    elongation = [elong(reg[i]) for i in range(N)]
    good = [i for i in range(N) if elongation[i] < 1.5]
    # Mask radius 1.5 FWHM (a star's light there is ~0.2 % of its peak). A template pixel is valid only where at least
    # 3 good frames have the asteroid outside the mask: a slow mover (14 px over the block against a 6.7 px
    # FWHM, on one of our nights) otherwise leaves its own light in the template, and subtracting it puts a negative ghost beside it.
    MASK = 1.5*2.355*sig_star
    yy, xx = np.mgrid[0:reg.shape[1], 0:reg.shape[2]]
    regm = reg[good].copy()
    for j, i in enumerate(good): regm[j][(xx - P[i, 0])**2 + (yy - P[i, 1])**2 < MASK**2] = np.nan
    nvalid = np.isfinite(regm).sum(0)
    tmpl = np.nanmedian(regm, 0); tvalid = nvalid >= 3
    tmpl = np.where(tvalid, tmpl, np.median(reg[good], 0)); del regm
    # PSF matching (star size and transparency change within a block, and a plain template leaves
    # star residuals that pull the asteroid's centroid). Per frame: Gaussian width and flux scale of the
    # registration stars; blur whichever of frame and template is sharper to the other's width, scale the template.
    def psf_stats(im):
        f_ = [gfit(im, *pos_ref[i], s0=sig_star) for i in list(pos_ref)[:30]]
        f_ = [x[0] for x in f_ if x]
        return float(np.median([x[3] for x in f_])), {i: x[0]*x[3]**2 for i, x in zip(list(pos_ref)[:30], f_)}
    sT, fT = psf_stats(tmpl)
    sig_f, scale_f, res, sig_eff = [], [], [], []
    for i in range(N):
        si, fi = psf_stats(reg[i])
        common = [j for j in fi if j in fT and fT[j] > 0]
        a_ = float(np.median([fi[j]/fT[j] for j in common])) if common else 1.0
        if si > sT:
            res.append(reg[i] - a_*ndimage.gaussian_filter(tmpl, np.sqrt(si**2 - sT**2)))
        else:
            res.append(ndimage.gaussian_filter(reg[i], np.sqrt(sT**2 - si**2)) - a_*tmpl)
        sig_f.append(si); scale_f.append(a_); sig_eff.append(max(si, sT))
    res = np.array(res); sig_eff = np.array(sig_eff)
    # single-frame SNR -> group size
    def snr_at(im, x, y):
        sm = ndimage.gaussian_filter(im[int(y)-60:int(y)+60, int(x)-60:int(x)+60], sig_star)
        sg = 1.4826*np.median(np.abs(sm - np.median(sm)))
        return sm[52:69, 52:69].max() / sg
    snr1 = float(np.median([snr_at(res[i], *P[i]) for i in good]))
    G = int(opts.get(f'g_{obj}', 1 if snr1 >= 20 else 3 if snr1 >= 6 else 5))
    Ng = len(good); off = (Ng % G)//2 if G > 1 else 0   # centre the groups in the block
    groups = [good[a:a + G] for a in range(off, Ng - G + 1, G)]
    rate = np.hypot(eph[fmid]['rate_ra'], eph[fmid]['rate_dec'])   # "/h
    trail = rate/60/rec['res'] * float(hdrs[imid]['EXPTIME'])/60         # px per exposure
    ang = np.arctan2(*(P[-1] - P[0])[::-1])                          # direction of motion in the image
    out = []
    for q in groups:
        r = q[len(q)//2]; k = files[r]; mjd = eph[k]['mjd']
        star = np.mean(reg[q], 0) + np.median(tmpl)
        # plate
        ra_g, dec_g = gaia_at(mjd)
        sx, sy = [np.array(v) - o for v, o in zip(w.world_to_pixel(SkyCoord(ra_g*u.deg, dec_g*u.deg)), (X0, Y0))]
        sel = np.where(inside & iso & (cat['G'] > 10) & (cat['G'] < 17.2))[0]
        meas = []
        for i in sel:
            f_ = gfit(star, sx[i], sy[i], s0=sig_star)
            if f_ and rawpeak_ok(star, f_[0][1], f_[0][2]) and abs(f_[0][3] - sig_star) < 0.5*sig_star:
                meas.append((i, f_[0][1], f_[0][2], f_[0][0]*2*np.pi*f_[0][3]**2))
        meas = np.array(meas)
        idx = meas[:, 0].astype(int)
        ra0, dec0 = eph[k]['ra'], eph[k]['dec']          # tangent point: predicted position (only a reference point)
        xi, eta = std_coords(ra_g[idx], dec_g[idx], ra0, dec0)
        x, y = meas[:, 1] - P[r, 0], meas[:, 2] - P[r, 1]
        quad = len(idx) >= 40
        ok = np.ones(len(idx), bool)
        for _ in range(5):
            A = design(x[ok], y[ok], quad)
            cx_, *_ = np.linalg.lstsq(A, xi[ok], rcond=None); cy_, *_ = np.linalg.lstsq(A, eta[ok], rcond=None)
            rx = (design(x, y, quad) @ cx_ - xi)*206265; ry = (design(x, y, quad) @ cy_ - eta)*206265
            sx_, sy_ = np.std(rx[ok]), np.std(ry[ok])
            new = (np.abs(rx) < 3*max(sx_, 0.05)) & (np.abs(ry) < 3*max(sy_, 0.05))
            if (new == ok).all(): break
            ok = new
        nfit = int(ok.sum()); npar = 6 if quad else 3
        if nfit < 8:
            out.append(dict(frames=q, ref_frame=r, file=os.path.basename(k), mjd=mjd, ok=False, why=f'plate: {nfit} stars')); continue
        rms_x = float(np.sqrt(np.sum(rx[ok]**2)/max(nfit - npar, 1))); rms_y = float(np.sqrt(np.sum(ry[ok]**2)/max(nfit - npar, 1)))
        # asteroid: star-subtracted frames moved onto frame r along the predicted motion
        Rchk = int(2*2.355*sig_star)
        sub_ok = all(tvalid[int(P[i, 1])-Rchk:int(P[i, 1])+Rchk+1, int(P[i, 0])-Rchk:int(P[i, 0])+Rchk+1].all() for i in q)
        src = res if sub_ok else reg                  # 'direct': no template where it would contain the asteroid
        mov = np.mean([ndimage.shift(src[i], ((P[r] - P[i])[1], (P[r] - P[i])[0]), order=3, mode='constant') for i in q], 0)
        sm = ndimage.gaussian_filter(mov, sig_star)
        yy0, xx0 = int(P[r, 1]), int(P[r, 0])
        win = sm[yy0-8:yy0+9, xx0-8:xx0+9]; py, px = np.unravel_index(np.argmax(win), win.shape)
        bgsg = 1.4826*np.median(np.abs(sm[yy0-60:yy0+60, xx0-60:xx0+60] - np.median(sm[yy0-60:yy0+60, xx0-60:xx0+60])))
        snr = float(win[py, px]/bgsg)
        sg_ = float(np.sqrt(np.mean(sig_eff[q]**2)))                 # the asteroid's width in this stack
        fa = pfit(mov, xx0 - 8 + px, yy0 - 8 + py, sg_, trail, ang, R=int(max(6, 2*sg_ + trail/2)))
        rec_g = dict(frames=q, ref_frame=r, file=os.path.basename(k), mjd=mjd, snr=snr, G=G,
                     plate=dict(n=nfit, n_cand=len(idx), quad=quad, rms_ra=rms_x, rms_dec=rms_y))
        if fa is None:
            rec_g['ok'] = False; out.append(rec_g); continue
        (amp, ax_, ay_, abg), (ex, ey) = fa
        Ast = design(np.array([ax_ - P[r, 0]]), np.array([ay_ - P[r, 1]]), quad)
        ra_a, dec_a = from_std(float((Ast @ cx_)[0]), float((Ast @ cy_)[0]), ra0, dec0)
        # per-axis errors: centroid (px -> arcsec via the plate's scale) and plate mean error
        scale = np.sqrt(abs(np.linalg.det(np.array([[cx_[0], cx_[1]], [cy_[0], cy_[1]]]))))*206265
        e_c = np.hypot(ex, ey)/np.sqrt(2)*scale
        err_ra = float(np.hypot(e_c, rms_x/np.sqrt(nfit))); err_dec = float(np.hypot(e_c, rms_y/np.sqrt(nfit)))
        # photometry: aperture 1.5 FWHM (+ half the trail for the asteroid), Gaia G zero point from the plate stars
        rap = 1.5*2.355*sig_star
        zps = [cat['G'][int(i)] + 2.5*np.log10(fl) for i, fl in zip(meas[ok][:, 0], [aperture(star[int(b)-40:int(b)+41, int(a)-40:int(a)+41], 40 + a - int(a), 40 + b - int(b), rap, rap + 6, rap + 16)
                                                                                for a, b in meas[ok][:, 1:3]]) if fl > 0 and 12.5 < cat['G'][int(i)] < 16.5]
        fa_ap = aperture(mov[int(ay_)-50:int(ay_)+51, int(ax_)-50:int(ax_)+51], 50 + ax_ - int(ax_), 50 + ay_ - int(ay_), rap + trail/2, rap + trail/2 + 6, rap + trail/2 + 16)
        mag = float(np.median(zps) - 2.5*np.log10(fa_ap)) if fa_ap > 0 and zps else None
        oc_ra = float(((ra_a - eph[k]['ra'] + 180) % 360 - 180)*np.cos(np.radians(dec_a))*3600); oc_dec = float((dec_a - eph[k]['dec'])*3600)
        # nearest catalogue star to the asteroid (during the group) that is no more than 2 mag fainter than it
        near = np.hypot(sx[:, None] - P[q][:, 0][None, :], sy[:, None] - P[q][:, 1][None, :]).min(1)
        brightish = cat['G'] < ((float(np.median(zps) - 2.5*np.log10(fa_ap)) if fa_ap > 0 and zps else 18) + 2)
        near_star = float(near[brightish].min()*scale) if brightish.any() else None
        rec_g.update(ok=True, ra=float(ra_a), dec=float(dec_a), err_ra=err_ra, err_dec=err_dec, centroid_err=float(e_c),
                     near_star_arcsec=near_star, psf_sigma_px=sg_, mode='sub' if sub_ok else 'direct',
                     mag_G=mag, zp_n=len(zps), zp_scatter=float(np.std(zps)) if zps else None,
                     oc_ra=oc_ra, oc_dec=oc_dec, pix=(float(ax_ + X0), float(ay_ + Y0)))
        out.append(rec_g)
    results[obj] = dict(scale=rec['res'], exptime=float(hdrs[imid]['EXPTIME']), n=N, G=G, snr1=snr1, star_fwhm_px=float(2.355*sig_star), trail_px=float(trail),
                        psf_sigma_frames=sig_f, psf_sigma_template=sT, flux_scale=scale_f,
                        frames=[os.path.basename(k) for k in files], elongation=elongation,
                        dropped_trailed=[os.path.basename(files[i]) for i in range(N) if i not in good],
                        dropped_other_pier=[os.path.basename(k) for k in other_pier],
                        reg_shift_range_px=float(np.hypot(*np.ptp(shifts, 0))), groups=out)
    okg = [o for o in out if o.get('ok')]
    pl = [o for o in out if 'plate' in o] or [dict(plate=dict(n=0, rms_ra=np.nan, rms_dec=np.nan))]
    oc = np.array([[o['oc_ra'], o['oc_dec']] for o in okg]) if okg else np.zeros((0, 2))
    drop = f" (dropped: {N - len(good)} trailed, {len(other_pier)} other pier)" if N - len(good) or other_pier else ''
    print(f"{obj:7} G={G} snr1={snr1:5.1f} fwhm={2.355*sig_star*rec['res']:.1f}\" positions {len(okg)}/{len(out)}  "
          f"plate n={np.median([o['plate']['n'] for o in pl]):.0f} rms {np.median([o['plate']['rms_ra'] for o in pl]):.2f}/{np.median([o['plate']['rms_dec'] for o in pl]):.2f}\"  "
          f"O-C mean {oc[:, 0].mean() if len(oc) else np.nan:+.2f} {oc[:, 1].mean() if len(oc) else np.nan:+.2f}\"  sd {oc[:, 0].std() if len(oc) > 1 else np.nan:.2f} {oc[:, 1].std() if len(oc) > 1 else np.nan:.2f}\"  "
          f"err {np.median([o['err_ra'] for o in okg]) if okg else np.nan:.2f}\"  mag {np.median([o['mag_G'] for o in okg if o['mag_G']]) if okg else np.nan:.2f}{drop}")
    # cut-outs: each group's asteroid stack with the fitted position
    fig, axs = plt.subplots(1, len(out), figsize=(2.6*len(out), 2.9))
    for a, o in zip(np.atleast_1d(axs), out):
        r = o['ref_frame']; q = o['frames']
        src = res if o.get('mode', 'sub') == 'sub' else reg
        mov = np.mean([ndimage.shift(src[i], ((P[r] - P[i])[1], (P[r] - P[i])[0]), order=1, mode='constant') for i in q], 0)
        c = ndimage.gaussian_filter(mov, sig_star)[int(P[r, 1])-40:int(P[r, 1])+41, int(P[r, 0])-40:int(P[r, 0])+41]
        sg = 1.4826*np.median(np.abs(c - np.median(c)))
        a.imshow(c/sg, cmap='gray', vmin=-3, vmax=8)
        if o.get('ok'): a.plot(o['pix'][0] - X0 - int(P[r, 0]) + 40, o['pix'][1] - Y0 - int(P[r, 1]) + 40, '+', color='r', ms=14)
        a.set_title(f"{q[0]}-{q[-1]} SNR {o.get('snr', 0):.0f}" + (' direct' if o.get('mode') == 'direct' else '') + (f"\nO-C {o['oc_ra']:+.1f} {o['oc_dec']:+.1f}" if o.get('ok') else ''), fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(os.path.join(os.path.dirname(OUT), 'cut', f'{TAG}_{obj}.png'), dpi=60); plt.close()
    json.dump(results, open(OUT, 'w'), indent=1)
