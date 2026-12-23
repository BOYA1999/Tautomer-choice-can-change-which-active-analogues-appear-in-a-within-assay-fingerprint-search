import csv
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from rdkit import Chem
from tautomer_review import Compound, ReviewIndex, demo, compare_rankings, read_compounds
from tautomer_review.cli import main
from tautomer_review.io import demo_index


class Rankings(unittest.TestCase):
    def test_exchange(self):
        out = compare_rankings(["a", "b", "c", "d"], ["e", "c", "f", "a"])
        self.assertEqual(out["fixed_p"], ["a", "b", "e", "c"])
        self.assertEqual(out["adaptive_p"], ["a", "b", "c", "e"])
        self.assertEqual(out["union"], ["a", "b", "c", "d", "e", "f"])
        self.assertEqual(out["turnover"], 2)

    def test_tie_preference(self):
        d = compare_rankings(["a", "b", "c"], ["d", "e", "f"], replace=0)
        self.assertTrue(d["adaptive_rank_tie"])
        self.assertEqual(d["adaptive_p"], ["a", "b", "d"])
        self.assertEqual(d["adaptive_c"], ["d", "e", "a"])
        self.assertEqual(d["fixed_c"], d["canonical"])

    def test_invalid(self):
        for a,b in (([],[]),(['q','q'],['z','y']),(['q'],['z','y']),([''],['q']),('a','b')):
            with self.assertRaises(ValueError):
                compare_rankings(a,b)
        with self.assertRaises(ValueError):
            compare_rankings(['a'], ['b'], replace=2)

    def test_example(self):
        d = demo()
        self.assertTrue(d["demo"])
        self.assertEqual(d["query_id"], "Q")
        self.assertEqual(d["turnover"], 4)
        self.assertTrue(d["switch"])
        self.assertEqual(d["outcomes"]["canonical"]["hit_ids"], ["A08"])
        self.assertFalse(d["outcomes"]["fixed_c"]["hit"])
        self.assertEqual(len(d["extended_p"]), len(d["union"]))
        self.assertEqual(len(d["extended_c"]), len(d["union"]))
        self.assertEqual(json.loads(json.dumps(d, allow_nan=False)), d)

    def test_invariance_and_numeric_id_ties(self):
        index = ReviewIndex([Compound("Q","CCCC",1000), Compound("A10","CCC",300),
                             Compound("A2","CCC",100),Compound("A1","CC",110)])
        for reverse, expected in [(False,"A2"),(True,"A10")]:
            r=index.review("Q", k=1, reverse_ties=reverse)
            self.assertFalse(r["fp_changed"])
            self.assertEqual(r["parent"],r["canonical"])
            self.assertEqual(r["parent"],[expected])
            self.assertEqual(r["gap_c"],0)
            self.assertFalse(r["switch"])
            self.assertEqual(r["outcomes"]["parent"]["hit"], not reverse)

    def test_input_failures(self):
        for val in ('0','-1','NaN','inF','>10','1 uM','1e500'):
            with self.assertRaises(ValueError):
                ReviewIndex([Compound('a','C',val)])
        with self.assertRaises(ValueError):
            ReviewIndex([Compound('a','C'),Compound('a','CC')])
        i = ReviewIndex([Compound('x','C')])
        with self.assertRaises(ValueError):
            i.review('x')
        with self.assertRaises(KeyError):
            i.review('na')
        with self.assertRaises(ValueError):
            i.review(Compound('x','CC'))
        for opt in [dict(k=0),dict(k=True),dict(replace=11),dict(fold=1),dict(active_nm=0)]:
            with self.assertRaises(ValueError):
                i.review(Compound('e','CC'), **opt)

    def test_equivalents(self):
        idx = ReviewIndex([Compound('a','C[C@H](O)CC'), Compound('b','C[C@@H](O)CC'),
                           Compound('z','CCO')])
        d = idx.review('a')
        self.assertEqual(d['parent'],['z'])
        self.assertIsNone(d['gap_p'])
        self.assertFalse(d['unique_first'])
        self.assertEqual(d['excluded_count'],2)
        self.assertEqual(d['size'],1)

    def test_external_query_and_unknowns(self):
        idx = ReviewIndex([Compound('a','CCN'),Compound('b','CCO')])
        d = idx.review(Compound('outside','CCC'))
        for field in ('available','active_change','switch','unique_first'):
            self.assertIsNone(d[field])
        self.assertIsNone(d['outcomes']['parent']['hit'])
        self.assertIsNone(d['outcomes']['parent']['active_count'])
        self.assertIsNone(d['outcomes']['parent']['best_nm'])

    def test_partial_activity_and_boundary(self):
        idx = ReviewIndex([Compound('a','CCN','0.03'),Compound('b','CCO')])
        d = idx.review(Compound('outside','CCC','0.30'))
        self.assertTrue(d['outcomes']['parent']['hit'])
        self.assertTrue(d['available'])
        self.assertFalse(d['outcomes']['parent']['complete'])
        self.assertIsNone(d['outcomes']['parent']['active_count'])
        d = idx.review(Compound('outside','CCC','0.29'))
        self.assertIsNone(d['outcomes']['parent']['hit'])
        self.assertIsNone(d['available'])

    def test_no_label_leakage(self):
        from importlib.resources import files
        with files("tautomer_review").joinpath('demo.csv').open() as stream:
            data=[Compound(z['id'],z['smiles'], 500 if z['id']=='Q' else
                           (1 if z['id']=='A08' else None)) for z in csv.DictReader(stream)]
        actual=ReviewIndex(data).review('Q')
        reference=demo()
        for key in reference['outcomes']:
            self.assertEqual(actual[key],reference[key])
        self.assertTrue(actual['active_change'])
        self.assertIsNone(actual['switch'])
        self.assertTrue(actual['outcomes']['canonical']['hit'])


class Files(unittest.TestCase):
    def test_batch_and_error_handling(self):
        with TemporaryDirectory() as tmp:
            room=Path(tmp)
            f=room/'x.csv'
            f.write_text('id,smiles,nm\n1,CC,500\n2,CCC,50\n3,CCO,\n',encoding='utf8')
            out=room/'out.jsonl'
            summary=room/'results.csv'
            self.assertEqual(main([str(f),'--all','-o',str(out),'--summary',str(summary)]),0)
            self.assertEqual([json.loads(ln)['query_id'] for ln in out.read_text().splitlines()],
                             ['1','2','3'])
            self.assertEqual(len(summary.read_text(encoding='utf-8-sig').splitlines()),4)
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                main([str(f),'--query','1','--output',str(f)])
            self.assertTrue(f.read_text().startswith("id,"))
            fail=room/'fail.csv'
            with self.assertRaises(SystemExit),redirect_stderr(io.StringIO()):
                main([str(f),'--query','9','--summary',str(fail)])
            self.assertFalse(fail.exists())

    def test_bad_csv(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'in.csv'
            for t in ['id,smiles,assay\nA,C,one\nB,CC,two', 'id,smiles,units\nA,C,uM',
                      'id,id,smiles\nA,B,CC', 'id,smiles\nA,C,extra','ID,smiles\nA,']:
                f.write_text(t,encoding='utf8')
                with self.assertRaises(ValueError):
                    read_compounds(f)

    def test_sdf(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'in.sdf'
            with Chem.SDWriter(str(f)) as wr:
                q=Chem.MolFromSmiles('CCCC')
                q.SetProp('_Name','a')
                q.SetProp('nm','0.5')
                wr.write(q)
            self.assertEqual(read_compounds(f), [Compound('a','CCCC','0.5')])

    def test_demo_cli(self):
        s=io.StringIO()
        with redirect_stdout(s):
            self.assertEqual(main(['--demo']),0)
        self.assertTrue(json.loads(s.getvalue())['demo'])

