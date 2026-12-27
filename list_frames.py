"""List the frames to plate-solve: the middle frame of each object's block (mid), its first and last (ends), or all.

Usage: python -I list_frames.py <data root> <out.txt> <mid|ends|all> <night folder, YYYY-MM-DD>
Expects <data root>/<object>/<night>/LIGHT/*.fits.
"""
import glob, os, sys
root, out, which = sys.argv[1], sys.argv[2], sys.argv[3]
night = sys.argv[4]
files = []
for d in sorted(glob.glob(os.path.join(root, '*', night, 'LIGHT'))):
    fs = sorted(glob.glob(os.path.join(d, '*.fits')))
    idx = {'mid': [len(fs)//2], 'ends': [0, len(fs)-1], 'all': range(len(fs))}[which]
    files += [fs[i].replace(chr(92), '/') for i in idx]
open(out, 'w').write('\n'.join(files) + '\n')
print(len(files))
