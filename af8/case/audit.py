"""Verify rankings, list membership and source records for the archived case."""
import hashlib, io, json, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
SUBMISSION = Path(os.environ["SUBMISSION"])
with zipfile.ZipFile(SUBMISSION / "Additional_file_8.zip") as archive:
    spec = json.loads(archive.read("case/checks.json"))
    ASSAY, MOL = spec["assay"], int(spec["query"])
    QUERY = "BDBMID" + str(MOL)
    del spec

def ids(strings):
    return [int(i.removeprefix("BDBMID")) for i in strings.split("|")]

def nostereo(smi):
    mol = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True)

def choose(start, other):
    """ID lists only. Neither scores nor endpoints enter the allocation."""
    shared = set(start)&set(other)
    fixed = start[:8] + [i for i in other if i not in start[:8]][:2]
    ranked = sorted((j,side,m) for side,row in enumerate([start,other])
                    for j,m in enumerate(row,1) if m not in shared)
    keep = shared | {m for _,_,m in ranked[:10-len(shared)]}
    adapt = [i for i in start if i in keep] + [i for i in other if i in keep-shared]
    assert len(set(fixed))==len(set(adapt))==len(adapt)==len(fixed)==10
    return fixed,adapt

def run():
    log = dict(assay=ASSAY,rdkit=rdBase.rdkitVersion,sha256={})
    with zipfile.ZipFile(SUBMISSION/"Additional_file_6.zip") as z:
        def read(k):
            b=z.read("R10_work/"+k)
            log["sha256"][k]=hashlib.sha256(b).hexdigest()
            return pd.read_csv(io.BytesIO(b),compression="gzip" if k.endswith(".gz") else None)
        s=read("output/patent_structures.csv.gz").query("assay==@ASSAY").sort_values("mid").set_index("mid")
        r=read("metrics/run/rankings.csv.gz").query("assay==@ASSAY and query==@QUERY and method=='ECFP4'")
        prev=read("metrics/run/lists.csv.gz").query("assay==@ASSAY and query==@QUERY and method=='OtherForm' and k==10 and side=='C'")
        patent=read("provenance/NLRP3_check.csv").query("in_panel==1")
    assert len(r)==len(prev)==1 and not s.empty
    r=r.iloc[0]
    assert r.unique_first and r.clear10 and r.vector_changed
    assert s.index.is_unique and s.canonical.map(nostereo).equals(s.achiral)
    me=s.loc[MOL]
    valid=s.achiral.ne(me.achiral)&s.source_block.ne(me.source_block)
    dup=s.achiral.duplicated(keep=False)|s.source_block.duplicated(keep=False)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
    fp=lambda smi: gen.GetFingerprint(Chem.MolFromSmiles(nostereo(smi)))
    fps=list(map(fp,s.achiral))
    log.update(records=len(s),eligible=int(valid.sum()),distinct_nonstereo=int(s.achiral.nunique()),
               registrations_in_duplicate_groups=int(dup.sum()),query=MOL,cutoff_nM=float(me.nM/10))
    order,stats,scores={}, {}, {}
    for name,k in [("P","parent"),("C","canonical")]:
        sim=pd.Series(DataStructs.BulkTanimotoSimilarity(fp(me[k]),fps),index=s.index)
        assert sim.idxmax()==MOL and (sim==sim.max()).sum()==1
        u=sim[valid].sort_values(ascending=False,kind="stable")
        row=u.head(10).index.tolist()
        assert row==ids(r[name+"_ids"]) and u.iloc[9]>u.iloc[10]
        assert row==u[~dup.reindex(u.index)].head(10).index.tolist()
        assert np.allclose(u.iloc[:10],np.fromstring(r[name+"_scores"],sep="|"),rtol=0,atol=1e-12)
        assert np.allclose(s.loc[row,"nM"],np.fromstring(r[name+"_nM"],sep="|"))
        stats[name]=dict(self_similarity=float(sim.max()),tenth=float(u.iloc[9]),eleventh=float(u.iloc[10]),
                         gap=float(u.iloc[9]-u.iloc[10]),unchanged_top10_excluding_duplicate_groups=True)
        order[name],scores[name]=row,u
    log["rankings"]=stats
    C,P=order["C"],order["P"]
    fixed,adaptive=choose(C,P)
    log["removed_from_C"] = {
        str(i): {name: int(u.index.get_loc(i) + 1) for name,u in scores.items()}
        for i in sorted(set(C)-set(fixed))
    }
    lists={"C":C,"P":P,"fixed":fixed,"adaptive":adaptive}
    selections={}
    for k,row in lists.items():
        values=s.loc[row,"nM"]
        selections[k]=dict(members=row,best_nM=float(values.min()),
                           inclusive=values[values<=me.nM/10].index.tolist(),
                           strict=values[values<me.nM/10].index.tolist())
    assert int(prev.iloc[0].loss) == int(bool(selections["C"]["inclusive"]) and not selections["fixed"]["inclusive"])
    log["C_first"]=selections
    policy=HERE.parent/"policy"/"lists.csv.gz"
    if policy.exists():
        chk=pd.read_csv(policy).query("assay==@ASSAY and query==@QUERY and side=='C'")
        assert len(chk)==1
        for k,col in [("C","base_ids"),("fixed","hybrid_ids"),("adaptive","adaptive_ids")]:
            assert lists[k]==ids(chk.iloc[0][col])
    # Explicitly keep the distinction between duplicate structures and repeated measurements.
    rows=[]
    for i in dict.fromkeys([MOL]+C+P):
        data=s.loc[i]
        assert not dup[i]
        source=patent.loc[patent.mid.eq(i)].sort_values("example")
        assert len(source)==data.n_rows and source.value_match.all()
        assert np.allclose(source.patent_IC50_uM*1000,source.bindingdb_IC50_nM)
        assert np.isclose(source.bindingdb_IC50_nM.median(),data.nM)
        pkey=Chem.MolToInchiKey(Chem.MolFromSmiles(data.parent))
        ckey=Chem.MolToInchiKey(Chem.MolFromSmiles(data.canonical))
        assert pkey==data.p_key==ckey==data.c_key==data.key
        assert data.canonical==data.achiral and nostereo(data.parent)==data.parent
        stereo=Chem.FindPotentialStereo(Chem.MolFromSmiles(data.canonical))
        assert all(str(atom.specified)=="Unspecified" for atom in stereo)
        rec=dict(mid=i,nM=float(data.nM),source_rows=int(data.n_rows),
                 patent_examples="|".join(map(str,source.example)),
                 patent_evidence="|".join(source.example_evidence),
                 source_nM="|".join(map(str,source.bindingdb_IC50_nM)),
                 parent_key=pkey,canonical_key=ckey,stereo_removed=False,
                 potential_stereo=len(stereo),unspecified_stereo=int(bool(stereo)))
        if i!=MOL:
            for k,u in scores.items():
                rec[k+"_rank"]=int(u.index.get_loc(i)+1)
                rec[k+"_similarity"]=float(u[i])
                rec[k+"_equal_score_count"]=int((u==u[i]).sum())
            for k,row in lists.items():
                rec["in_"+k]=int(i in row)
        rows.append(rec)
    out=pd.DataFrame(rows).convert_dtypes()
    out.to_csv(HERE/"neighbours.csv",index=False,lineterminator="\n")
    log["unspecified_stereo_ids"] = out.loc[out.unspecified_stereo.eq(1),"mid"].astype(int).tolist()
    (HERE/"checks.json").write_text(json.dumps(log,indent=2)+"\n",encoding="utf-8")
    return lists,s.nM.to_dict(),log

if __name__=="__main__":
    print(json.dumps(run()[2]["C_first"],indent=2))
