"""Master calibration frames (median, built in strips): dark, dark flat and normalised flat.

Usage: python -I masters.py <data root> <night folder, YYYY-MM-DD> <out dir> [--exptime 60]
         [--dark-night YYYY-MM-DD] [--dark-root <root>]     (when the darks are from another night)
Darks (as long as the light frames: --exptime) are taken from the dark night's DARK folder; dark flats are the DARK frames whose exposure matches
the flats. Writes dark.fits, darkflat.fits, flat.fits (float32; flat = (median flat - dark flat) / its median).
"""
import argparse, glob, os
import numpy as np
from astropy.io import fits

ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('night'); ap.add_argument('out')
ap.add_argument('--exptime', type=float, default=60); ap.add_argument('--dark-night'); ap.add_argument('--dark-root')
a = ap.parse_args()
root, night, out, dark_night, dark_root = a.root, a.night, a.out, a.dark_night or a.night, a.dark_root or a.root
os.makedirs(out, exist_ok=True)


def exptime(f):
    return float(fits.getheader(f)['EXPTIME'])


def median_stack(files, name, strip=400):
    h0 = fits.getheader(files[0]); H, W = h0['NAXIS2'], h0['NAXIS1']
    res = np.empty((H, W), np.float32)
    hds = [fits.open(f, memmap=True, do_not_scale_image_data=True) for f in files]
    for y in range(0, H, strip):
        res[y:y+strip] = np.median(np.array([hd[0].section[y:y+strip, :].astype(np.float32) + hd[0].header.get('BZERO', 0)
                                             for hd in hds]), 0)
    for hd in hds: hd.close()
    print(f"{name}: {len(files)} frames, median level {np.median(res):.1f}")
    return res


flats = sorted(glob.glob(f'{root}/{night}/FLAT/*.fits'))
fexp = exptime(flats[0])
darkflats = [f for f in sorted(glob.glob(f'{root}/{night}/DARK/*.fits')) if abs(exptime(f) - fexp) < 0.01]
assert flats and darkflats, (len(flats), len(darkflats))

if not os.path.exists(f'{out}/dark.fits'):
    darks = [f for f in sorted(glob.glob(f'{dark_root}/{dark_night}/DARK/*.fits')) if abs(exptime(f) - a.exptime) < 0.01]
    assert darks, f'no {a.exptime:g} s darks in {dark_root}/{dark_night}/DARK'
    fits.writeto(f'{out}/dark.fits', median_stack(darks, f'dark {a.exptime:g} s'), overwrite=True)
df = median_stack(darkflats, f'dark flat {fexp:.2f} s')
fits.writeto(f'{out}/darkflat.fits', df, overwrite=True)
fl = median_stack(flats, f'flat {fexp:.2f} s') - df
fl /= np.median(fl)
print(f"flat: normalised, 1-99 % range {np.percentile(fl, 1):.3f}..{np.percentile(fl, 99):.3f}")
fits.writeto(f'{out}/flat.fits', fl.astype(np.float32), overwrite=True)
