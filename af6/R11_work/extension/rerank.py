"""Rebuild extension rankings from the selected rows, using the R10 routines and frozen R9 models."""
import argparse,os,sys,subprocess,tempfile,shutil
from pathlib import Path
p=argparse.ArgumentParser()
B=Path(__file__).resolve().parent
project=B.parents[1]
p.add_argument('--r10',type=Path,default=Path(os.environ.get('R10',project/'R10_work')))
p.add_argument('--af4',type=Path,default=Path(os.environ.get('AF4',project.parent/'af4')))
p.add_argument('--models',type=Path,default=Path(os.environ.get('CHECKPOINTS',project/'models')))
p.add_argument('--out',type=Path,default=B/'run')
args=p.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
def call(code,*args):
 subprocess.run([sys.executable,'-u','-B',str(code),*map(str,args)],check=True)
m=args.r10/'metrics'
call(m/'evaluate.py','prepare','--out',args.out,'--input',B/'output/patent_structures.csv.gz')
with tempfile.TemporaryDirectory(dir=B) as temp:
 cache=Path(temp)
 call(args.r10/'models/embed_patents.py','--strings',args.out/'strings.csv','--af4',args.af4,'--models',args.models,'--out',cache)
 for item in ['model_manifest.json','token_quality.csv','token_vocabulary.json']:
  shutil.copyfile(cache/item,args.out/item)
 call(m/'evaluate.py','run','--out',args.out,'--embeddings',cache)
call(m/'validate.py','--out',args.out)
call(m/'ties.py','--out',args.out)
call(m/'chemistry.py','--out',args.out)

