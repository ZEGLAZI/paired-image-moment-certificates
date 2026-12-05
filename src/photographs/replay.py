"""Rebuild the photographed-pair and burst tables from the supplied measured inputs."""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=3);p.add_argument('--skip-transfer',action='store_true');args=p.parse_args()
    root=Path(__file__).resolve().parent;source=root/'study';env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(name,*argv):subprocess.run([sys.executable,str(root/name),*map(str,argv)],check=True,env=env)
    def table(a,b):
        x=pd.read_csv(a,float_precision='round_trip');y=pd.read_csv(b,float_precision='round_trip');pd.testing.assert_frame_equal(x,y,rtol=2e-10,atol=1e-14)
    with tempfile.TemporaryDirectory(prefix='photographed-pairs-') as name:
        d=Path(name)
        for sub in ('frames','models'):shutil.copytree(source/sub,d/sub)
        for exe in ('camera.py','enclose.py'):run(exe,'--study',d,'--workers',args.workers)
        run('summarize.py',d);run('trace_cotton.py',d)
        for f in (source/'summary').glob('*.csv'):table(f,d/'summary'/f.name)
        a=sorted(f.name for f in (source/'certified').glob('*.csv.gz'));b=sorted(f.name for f in (d/'certified').glob('*.csv.gz'));assert a==b
        for f in a:table(source/'certified'/f,d/'certified'/f)
        for b,enrolment in [('burst',8),('burst_followup',1)]:
            target=d/b;target.mkdir()
            for f in ['locations.csv','features.npz','models.npz']:shutil.copy(source/b/f,target/f)
            run('burst_audit.py',target,'--enrolment',enrolment)
            for f in ['burst_summary.json']+(['radii.json'] if enrolment==1 else []):assert (source/b/f).read_bytes()==(target/f).read_bytes(),f
            if enrolment==1:
                for f in ['test_pairs.csv','test_targets.csv','held_repeats.csv','calibration.csv']:table(source/b/f,target/f)
        if not args.skip_transfer:run('transfer/check_numbers.py',root/'transfer/results')
    print('Archived classifications, counterexamples, intervals and aggregate tables reproduced.')

if __name__=='__main__':main()
