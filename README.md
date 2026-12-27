# Asteroid astrometry scripts

The Python scripts that Southern Carina Observatory in Chile used to measure the 92 asteroid positions that earned it the Minor Planet Center code **X32**. Juan and Claude, Anthropic's AI, wrote them together.

They turn a night of ordinary frames into positions, brightnesses and a report in the MPC's ADES format. They write files and never send anything to the MPC.

**This is one observatory's working code, not a finished program.** If you want something with buttons, look at Astrometrica or Tycho Tracker. If you want to see how each step works, or adapt it, read on.

## Try it without a telescope

```
pip install -r requirements.txt
python demo.py some-empty-folder
```

In about a minute, it makes a small invented night, measures it and compares the result with the known answer. The invented asteroid sits 0.4″ away from its prediction, to show that the scripts measure the frames and don't copy the prediction.

## What you need for real frames

- Python 3.10 or newer, with the packages in `requirements.txt`.
- FITS frames as N.I.N.A. writes them. The scripts read `OBJECT` (the asteroid's number), `MJD-AVG` (the middle of the exposure), `EXPTIME`, `PIERSIDE` and `SITELAT`/`SITELONG`/`SITEELEV`.
- An accurate computer clock.
- PixInsight with its local Gaia DR3/SP catalogue, for plate solving and the star lists. You can replace it if you produce the same two files (see below).

Folders:

```
<data root>/<asteroid number>/<night>/LIGHT/*.fits
<data root>/<night>/FLAT/*.fits
<data root>/<night>/DARK/*.fits      darks as long as the lights, and dark flats as long as the flats
```

Make a work folder with `solve/` and `gaia/` inside it.

## The steps

| | Command | What it does |
|---|---|---|
| 1 | `python -I list_frames.py <data root> work/list_mid.txt mid <night>` | Lists the middle frame of each asteroid |
| 2 | Edit the two paths in `solve.js`, then run it in PixInsight | Plate-solves those frames |
| 3 | `python -I ephem.py <data root> work/ephem.json <night>` | Gets the predicted positions from JPL Horizons |
| 4 | `python -I gaia_fields.py gaia.js work/gaia n1=work/ephem.json`, then run `gaia.js` in PixInsight | Lists the Gaia stars around each asteroid |
| 5 | `python -I masters.py <data root> <night> work/masters` | Makes the master dark and flat |
| 6 | `python -I stack.py work` | Optional: shows whether a faint asteroid is there at all |
| 7 | `python -I measure.py work work/masters work/gaia/n1_ work/n1.json` | Measures the positions and brightnesses |
| 8 | `python -I ades.py work/n1.json --frame … --out …` | Writes the ADES report (run it with `-h` for the options) |

If a frame won't solve, `vote.py` can often do it with the help of one that did.

**Without PixInsight,** produce these yourself:

- `solve/<any name>.json`, one for each asteroid: `file` (path as in `ephem.json`), `res` (arcseconds a pixel) and `grid`, a list of `[x, y, RA, Dec]` across the frame in degrees, where the first pixel's centre is at 0.5, 0.5.
- `gaia/<tag>_<number>.csv` with the columns `ra,dec,plx,pmra,pmdec,G,BP,RP,flags`, at epoch J2016.0.

## Before you trust a result

- **Look at the cut-outs** in `cut/`. A number can look fine beside a star that spoiled it.
- **The prediction is a check, not the answer.** The scripts use it to know where to look, to stack along the motion, and to mask the asteroid out of the star template. `ades.py` also drops positions more than 1″ from it. That suits numbered asteroids with well-known orbits and would be wrong for a new object.
- **Numbered asteroids only.** The report has no support for provisional designations.
- **Validate the report** with the [IAU's ADES tools](https://github.com/IAU-ADES/ADES-Master), then with the MPC's test submission, and read the MPC's current rules before sending the real one.
- **Tested on one setup:** a 140 mm refractor and a ZWO ASI6200MM Pro, 60-second frames, about 0.77″ a pixel.

## Privacy

`ephem.py` sends JPL only the asteroid's number and the times. The site's coordinates stay on your computer, but they can be worked out from `ephem.json`, and a report made without an observatory code states them. `.gitignore` leaves both out.

## Links

- [Southern Carina Observatory](https://www.southerncarina.com)
- [How to measure an asteroid from your own observatory](https://www.southerncarina.com/articles/how-to-measure-an-asteroid): the method behind these scripts, step by step
- [How the observatory got its code](https://www.southerncarina.com/articles/x32-mpc-station-code)
- [X32's live sky](https://x32.southerncarina.com)

## Licence

[MIT](LICENSE)
