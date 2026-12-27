"""Write a PixInsight script that dumps the local Gaia DR3/SP catalogue (with proper motions) around each object's
track, for measure.py. Run the result with:
  PixInsight.exe -n=7 --automation-mode --force-exit -r=<out.js>
Usage: python -I gaia_fields.py <out.js> <csv out dir> <tag>=<ephem.json> [<tag>=<ephem.json> ...] [radius=0.3]
Writes <csv out dir>/<tag>_<object>.csv with ra,dec,plx,pmra,pmdec,G,BP,RP,flags (epoch J2016.0; pmra includes cos dec).
radius is in degrees: 0.3 is enough for measure.py, but vote.py needs the whole frame covered.
Crowded Milky Way fields take a few minutes each.
No PixInsight? Any Gaia DR3 query that gives the same columns will do (measure.py uses ra, dec, pmra, pmdec and G).
"""
import json, re, sys
import numpy as np
out_js, csv_dir = sys.argv[1], sys.argv[2].replace(chr(92), '/')
radius = next((float(a[7:]) for a in sys.argv[3:] if a.startswith('radius=')), 0.3)
js = ['var Q, out;']
for arg in [a for a in sys.argv[3:] if not a.startswith('radius=')]:
    tag, eph = arg.split('=', 1)
    e = json.load(open(eph))
    for o in sorted({v['obj'] for v in e.values()}):
        # these end up in a script that PixInsight runs, so take nothing but a plain number and a plain tag
        if not re.fullmatch(r'[0-9]+', str(o)): sys.exit(f'not an asteroid number: {o!r}')
        if not re.fullmatch(r'\w+', tag): sys.exit(f'use only letters, digits and _ in the tag: {tag!r}')
        v = [x for x in e.values() if x['obj'] == o]
        ra = np.degrees(np.arctan2(np.mean([np.sin(np.radians(x['ra'])) for x in v]), np.mean([np.cos(np.radians(x['ra'])) for x in v]))) % 360
        dec = np.mean([x['dec'] for x in v])
        js.append(f'''Q = new Gaia; Q.command = "search"; Q.dataRelease = Gaia.prototype.DataRelease_3_SP;
Q.centerRA = {ra:.6f}; Q.centerDec = {dec:.6f}; Q.radius = {radius}; Q.magnitudeHigh = 17.5; Q.generateTextOutput = false; Q.executeGlobal();
out = new File; out.createForWriting( {json.dumps(f'{csv_dir}/{tag}_{o}.csv')} );
out.outTextLn( "ra,dec,plx,pmra,pmdec,G,BP,RP,flags" );
for ( var i = 0; i < Q.sources.length; ++i ) {{ var s = Q.sources[i]; out.outTextLn( s[0]+","+s[1]+","+s[2]+","+s[3]+","+s[4]+","+s[5]+","+s[6]+","+s[7]+","+s[8] ); }}
out.close();''')
open(out_js, 'w').write('\n'.join(js) + '\n')
print(len(js) - 1, 'queries ->', out_js)
