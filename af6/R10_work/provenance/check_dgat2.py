"""Compare patent US12630528B2 Table 1 with the December BindingDB sources and selected rows.
Run from any folder using Python 3.10+. Reads only public inputs. No network or model required.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = "US12630528-B2"
PANEL = "US12630528_1618_1_Q96PD7_IC50"
URL = "https://patents.google.com/patent/US12630528B2/en"
BINDINGDB = "https://www.bindingdb.org/rwd/bind/downloads/"
MD5 = dict(Patents="8fe491aa32baa9bca9afb824361f50e6", Assays="3712207683b6dff170d76594886a1f04",
           rsid_eaids="779311a715d1f3b67086f8ac9ad770cc")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def lines(folder, dataset):
    filename = f"BindingDB_{dataset}_202612_tsv.zip"
    path = folder / filename
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    require(h.hexdigest() == MD5[dataset], f"Unexpected {filename}")
    with zipfile.ZipFile(path) as z, z.open(f"BindingDB_{dataset}_202612.tsv") as stream:
        next(stream)
        yield from stream

def parse_value(s):
    m = re.fullmatch(r"([<>]?)([0-9]+(?:\.[0-9]+)?)", s.strip())
    require(m, f"Unrecognized endpoint value {s}")
    return (m[1] or "="), Decimal(m[2])

def check(raw, selected, output):
    with (HERE / "DGAT2_Table1.csv").open(encoding="utf-8-sig", newline="") as f:
        source = [(int(r['example']), r['patent_IC50_uM']) for r in csv.DictReader(f)]
    require([i for i, _ in source] == list(range(1,len(source)+1)) and source, "Patent example sequence")
    table = dict(source)
    records = {}
    for line in lines(raw, "Patents"):
        if b"12630528" not in line:
            continue
        row = line.split(b"\t",45)
        if row[21].strip() != DOC.encode("ascii"):
            continue
        r = [v.decode("utf-8", "replace").strip() for v in row[:45]]
        require((r[6],r[7],r[16],r[18],r[39],r[43],r[44]) ==
                ("Diacylglycerol O-acyltransferase 2","Homo sapiens","US Patent",
                 "10.7270/Q2RF610M","1","DGAT2_HUMAN","Q96PD7"), f"Target/source {r[0]}")
        labels = re.findall(r"US12630528,\s*Example\s+(\d+)\b", r[5], re.I)
        require(len(labels) == 1, f"Example extraction for {r[0]}")
        i = int(labels[0])
        require(i in table and i not in records, f"Duplicate/unknown example {i}")
        records[i] = r
    require(set(records)==set(table), "Missing example")
    for field in (0,4):
        require(len({r[field] for r in records.values()}) == len(table), f"Nonunique field {field}")
    ids = {r[0].encode("ascii") for r in records.values()}
    mapped = Counter()
    for line in lines(raw, "rsid_eaids"):
        key, group = line.rstrip().split(b"\t", 1)
        if key in ids:
            require(group==b"1618_1", f"Unexpected assay for {key}")
            mapped[key]+=1
    require(mapped==Counter(ids), "Incomplete or duplicate RSID mapping")
    assay = [line.decode("utf-8").strip().split("\t",3) for line in lines(raw,"Assays")
             if line.startswith(b"1618\t1\t")]
    require(len(assay)==1 and "DGAT2" in assay[0][2] and "DGAT2" in assay[0][3], "Assay identity")
    require("3 nM to 10" in assay[0][3], "Assay range")
    with gzip.open(selected, "rt", encoding="utf-8-sig", newline="") as f:
        sub = [r for r in csv.DictReader(f) if r["panel"]==PANEL]
    sel = {r["rsid"]: r for r in sub}
    require(len(sel)==len(sub) and set(sel)<={k.decode() for k in ids}, "Invalid selected RSIDs")
    out = []
    dup = defaultdict(list)
    for i, v in source:
        r=records[i]
        q,um=parse_value(v)
        relation,nm=parse_value(r[9])
        same=relation==q and nm==um*1000
        included=r[0] in sel
        if included:
            dup[r[1]].append(i)
            s=sel[r[0]]
            require(s["mid"]==r[4] and Decimal(s["nM"])==nm and s["eaid"]=="1618_1" and
                    s["endpoint"]=="IC50" and s["uniprot"]=="Q96PD7", f"Selection mismatch {i}")
        out.append(dict(example=i,rsid=r[0],mid=r[4],eaid="1618_1",patent_IC50_uM=v,
                        bindingdb_IC50_nM=r[9],qualifier=q,match=int(same),in_exact_panel=int(included),
                        above_test_range=int(q=="=" and nm>10000),source_connectivity=r[3][:14]))
    dups=[group for group in dup.values() if len(group)>1]
    blocks=Counter(r["source_connectivity"] for r in out if r["in_exact_panel"])
    for row in out:
        row["in_repeated_smiles_group"]=int(any(row["example"] in g for g in dups))
        row["in_repeated_block_group"]=int(row["in_exact_panel"] and blocks[row["source_connectivity"]]>1)
    exact = [r for r in out if r["qualifier"]=="="]
    summary = dict(
        document=DOC, patent_table=1, url=URL, accessed="2026-12-15",
        published_grant="2026-05-19", earlier_application="US20230078941A1",
        earlier_application_published="2023-03-16", international_publication="WO2021133035A1",
        BindingDB_sources=[BINDINGDB+f"BindingDB_{k}_202612_tsv.zip" for k in MD5],
        BindingDB_entry_DOI="10.7270/Q2RF610M", BindingDB_assay="1618_1",
        BindingDB_publication_field=sorted({r[23] for r in records.values()}),
        BindingDB_entry_date_field=sorted({r[24] for r in records.values()}),
        assay_name=assay[0][2], target="DGAT2_HUMAN", accession="Q96PD7",
        patent_examples=len(table), unique_mids=len(records), unique_mapped_reactant_set_ids=len(mapped),
        matched_IC50_and_qualifier=sum(r["match"] for r in out),
        mismatch_examples=[r["example"] for r in out if not r["match"]],
        exact=len(exact), censored=len(out)-len(exact), selected=len(sel),
        eligible_active=sum(Decimal(r["bindingdb_IC50_nM"])<=1000 for r in exact),
        mismatched_selection=[r["example"] for r in out if r["in_exact_panel"]!=(r["qualifier"]=="=")],
        exact_above_test_range=[r["example"] for r in out if r["above_test_range"]],
        unique_selected_source_SMILES=len(dup), repeated_selected_smiles_examples=dups,
        unique_selected_source_blocks=len(blocks),
        selected_in_repeated_connectivity_groups=sum(v for v in blocks.values() if v>1))
    output.mkdir(parents=True,exist_ok=True)
    with (output/"DGAT2_check.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    report=json.dumps(summary,indent=2,ensure_ascii=False)
    (output/"DGAT2_check.json").write_text(report+"\n",encoding="utf-8")
    print(report)
    require(not summary['mismatch_examples'] and not summary['mismatched_selection'], "See discrepancies")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,default=HERE.parent.parent / "data" / "BindingDB_202612")
    parser.add_argument("--selected",type=Path,default=HERE.parent / "output" / "selected_rows.csv.gz")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    check(args.raw_dir,args.selected,args.out)

