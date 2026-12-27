// PixInsight: plate-solve each listed frame against the local Gaia DR3/SP catalogue and write an image-to-sky grid.
// Run: PixInsight.exe -n=7 --automation-mode --force-exit -r=solve.js
// Uses the ImageSolver script that comes with PixInsight (written for 1.9.4 on Windows).
#feature-id    Utilities > AsteroidSolve
#include <pjsr/DataType.jsh>
#define SETTINGS_MODULE "SOLVER"
#define TITLE "AsteroidSolve"
#define STAR_CSV_FILE (File.systemTempDirectory + "/asteroidsolve-stars.csv")
#define SETTINGS_MODULE_SCRIPT "SOLVER"
#include "C:/Program Files/PixInsight/src/scripts/AdP/WCSmetadata.jsh"
#include "C:/Program Files/PixInsight/src/scripts/AdP/AstronomicalCatalogs.jsh"
#define USE_SOLVER_LIBRARY true
#include "C:/Program Files/PixInsight/src/scripts/AdP/ImageSolver.js"

// Edit these two: a folder for the results, and the list written by list_frames.py.
var OUTDIR = "C:/path/to/workdir/solve";
var LIST = "C:/path/to/workdir/list_mid.txt";

function main()
{
   var files = File.readLines( LIST ).filter( function( s ) { return s.trim().length > 0; } );
   var log = new File;
   log.createForWriting( OUTDIR + "/run.log" );
   for ( var k = 0; k < files.length; ++k )
   {
      var f = files[k].trim();
      var base = File.extractName( f );
      var t0 = Date.now(); console.beginLog();
      var rec = { file: f, ok: false };
      try
      {
         var w = ImageWindow.open( f )[0];
         var img = w.mainView.image;
         rec.w = img.width; rec.h = img.height;
         var solver = new ImageSolver();
         solver.Init( w, false );
         solver.solverCfg.showStars = false;
         solver.solverCfg.showStarMatches = false;
         solver.solverCfg.showDistortion = false;
         solver.solverCfg.showSimplifiedSurfaces = false;
         solver.solverCfg.generateErrorImg = false;
         solver.solverCfg.generateDistortModel = false;
         solver.solverCfg.distortionCorrection = true;
         solver.solverCfg.catalogMode = CatalogMode.prototype.LocalXPSDServer; solver.solverCfg.catalog = "GaiaDR3SP_XPSD";
         solver.solverCfg.autoMagnitude = false; solver.solverCfg.magnitude = 15;
         rec.seed = { ra: solver.metadata.ra, dec: solver.metadata.dec, res: solver.metadata.resolution * 3600 };
         if ( solver.SolveImage( w ) )
         {
            rec.ok = true;
            rec.catalog = solver.catalogName;
            rec.res = solver.metadata.resolution * 3600;
            var grid = [];
            var NX = 24, NY = 16;
            for ( var j = 0; j <= NY; ++j )
               for ( var i = 0; i <= NX; ++i )
               {
                  var x = i * img.width / NX, y = j * img.height / NY;
                  var p = solver.metadata.Convert_I_RD( new Point( x, y ), true );
                  grid.push( [ x, y, p.x, p.y ] );
               }
            rec.grid = grid;
         }
         w.forceClose();
      }
      catch ( e )
      {
         rec.error = e.toString();
      }
      rec.sec = ( Date.now() - t0 ) / 1000; rec.console = console.endLog().toString();
      var out = new File;
      out.createForWriting( OUTDIR + "/" + base + ".json" );
      out.outTextLn( JSON.stringify( rec ) );
      out.close();
      log.outTextLn( base + " ok=" + rec.ok + " cat=" + rec.catalog + " res=" + rec.res + " sec=" + rec.sec + ( rec.error ? " ERR " + rec.error : "" ) );
      log.flush();
   }
   log.outTextLn( "DONE" );
   log.close();
}
main();
