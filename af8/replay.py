"""Recompute the numerical analyses in a writable copy of this directory."""
import argparse,os,sys,subprocess,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent
arg=argparse.ArgumentParser(description=__doc__)
arg.add_argument('submission',type=Path,help='folder with the original Additional_file_{2,4,6,8}.zip archives')
arg.add_argument('--verify-only',action='store_true',help='check existing numerical outputs in this copy')
args=arg.parse_args()
D=args.submission.resolve()
if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
 raise SystemExit("Run with assertions enabled and unset PYTHONOPTIMIZE.")
for i in ((2,6) if args.verify_only else (2,4,6,8)):
 f=D/('Additional_file_%d.zip'%i)
 if not zipfile.is_zipfile(f):raise FileNotFoundError(f)
env={**os.environ,'SUBMISSION':str(D),'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1'}
def run(program):
 p=B/program
 print('Running',program,flush=True)
 subprocess.run([sys.executable,'-B',p.name],cwd=p.parent,env=env,check=True)
if not args.verify_only:
 for name in ('chem/features.py','chem/contexts.py','chem/summarise.py','edge/run.py','edge/stats.py','policy/policy.py','policy/strict.py','policy/source_audit.py','policy/ties.py','transfer/proximity.py','transfer/transport.py','transfer/policy_subsets.py','transfer/retention.py','resolution/resolution.py','case/audit.py'):
  run(name)
run('audit/verify.py')
print('Finished.')
