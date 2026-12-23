"""Run the additional 40–59-registration cohort."""
from pathlib import Path
import importlib,sys,argparse
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--db',type=Path,help='Optional ChEMBL 37 SQLite source to rebuild the selected-panel CSV')
    cli.add_argument('--archive',type=Path,default=ROOT/'inputs/benchmark.zip')
    cli.add_argument('--jobs',type=int,default=6)
    cli.add_argument('--replay-only',action='store_true')
    args=cli.parse_args()
    out=R/'repeat'
    out.mkdir(exist_ok=True)
    original=pd.read_csv(R/'assay_selection.csv').query('selected')
    base=pd.read_csv(R/'structures.csv').query('reason=="kept"')
    if args.db:
        mod=importlib.import_module('01_select')
        mod.SEL=out
        sys.argv=[sys.argv[0],'--db',str(args.db)]
        mod.main(reserve=original)
    reserve=pd.read_csv(out/'assay_selection.csv').query('selected')
    assert not set(original.target)&set(reserve.target)
    assert not set(original.doi.str.lower())&set(reserve.doi.str.lower())
    if not args.replay_only:
        mod=importlib.import_module('02_structures')
        mod.R=out
        sys.argv=[sys.argv[0],'--archive',str(args.archive),'--jobs',str(args.jobs)]
        mod.main(reserve=base)
    for key in ['03_search','07_thresholds','08_budget']:
        mod=importlib.import_module(key)
        mod.R=out
        mod.main()
