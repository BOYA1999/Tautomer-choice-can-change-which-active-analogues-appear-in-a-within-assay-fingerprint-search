"""Rebuild the extension from the selected measured records and the original benchmark archive."""
from pathlib import Path
import sys, subprocess, argparse, os
ROOT=Path(__file__).resolve().parent
def run(name,*args):
    path=ROOT/'code'/(name+'.py')
    print('Running',name,flush=True)
    env=dict(os.environ,PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,"-B",str(path),*args],cwd=ROOT,env=env,check=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--prepared',action='store_true',help='Start with the archived structure tables')
    parser.add_argument('--db',type=Path,help='Rebuild panel selection from a ChEMBL 37 SQLite database')
    args=parser.parse_args()
    if args.db and args.prepared:parser.error('Choose either --db or --prepared')
    jobs=['--jobs',str(args.jobs)]
    db=['--db',str(args.db.resolve())] if args.db else []
    if db:run('01_select',*db)
    if not args.prepared:run('02_structures',*jobs)
    for name in ['03_search','04_attribution','05_summary','07_thresholds','08_budget']:run(name)
    run('09_repeat',*jobs,*db,*(['--replay-only'] if args.prepared else []))
    for name in ['10_dependence','12_robustness']:run(name)
    if args.db:run('06_source_check','--database',str(args.db.resolve()))
if __name__=='__main__':main()