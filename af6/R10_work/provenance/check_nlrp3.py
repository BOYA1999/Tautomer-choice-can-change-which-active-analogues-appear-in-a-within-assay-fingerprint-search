"""Check US20240287079A1 Table 3 against BindingDB and the retained series.
Requires the adjacent check_dgat2.py for the verified local December release reader.
"""
from __future__ import annotations
from check_dgat2 import HERE, lines, require
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median
import argparse, csv, gzip, json, re

DOC = "US20240287079"
PANEL = "US20240287079_12293_1_Q96P20_IC50"
URL = "https://patents.google.com/patent/US20240287079A1/en"

def read_selected(path):
    with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as f:
        return [r for r in csv.DictReader(f) if r["panel"]==PANEL]

def check(raw, selected, structures, output):
    with (HERE / "NLRP3_Table3.csv").open(encoding="utf-8-sig", newline="") as f:
        source = list(csv.DictReader(f))
    require([int(r["example"]) for r in source]==list(range(1,len(source)+1)) and source, "Example sequence")
    table = {int(r["example"]):r["patent_IC50_uM"] for r in source if r["patent_IC50_uM"]}
    require(table, "Expected numeric IC50s")
    require(all((not r["patent_IC50_uM"]) == bool(r["inhibition_percent"] and r["test_concentration_uM"])
                for r in source), "Single-dose rows")
    records = {}
    for line in lines(raw,"Patents"):
        if DOC.encode() not in line:
            continue
        row=line.split(b"\t",45)
        if row[21].strip() != DOC.encode():
            continue
        r=[s.decode("utf-8","replace").strip() for s in row[:45]]
        require((r[6],r[7],r[16],r[18],r[39],r[43],r[44]) ==
                ("NACHT, LRR and PYD domains-containing protein 3","Homo sapiens","US Patent",
                 "10.7270/Q2TM7GG0","1","NLRP3_HUMAN","Q96P20"), f"Unexpected descriptor for RSID {r[0]}")
        require(int(r[0]) not in records, "Duplicate RSID")
        records[int(r[0])] = r
    require(len(records)==len(table), "Source count")
    mapped=Counter()
    ids={str(i).encode() for i in records}
    for line in lines(raw,"rsid_eaids"):
        key, group = line.rstrip().split(b"\t",1)
        if key in ids:
            require(group==b"12293_1", "Unexpected assay")
            mapped[key]+=1
    require(mapped==Counter(ids), "Incomplete RSID mapping")
    assay=[line.decode("utf-8").strip().split("\t",3) for line in lines(raw,"Assays")
           if line.startswith(b"12293\t1\t")]
    require(len(assay)==1 and "NLRP3" in assay[0][2] and "THP1-Null" in assay[0][3], "Assay identity")
    original=read_selected(selected)
    sel={int(r["rsid"]):r for r in original}
    require(len(sel)==len(original) and set(sel)<=set(records), "Invalid selection")
    med=read_selected(structures)
    structures_by_mid={int(r["mid"]):r for r in med}
    require(len(med)==len(structures_by_mid), "Multiple selected rows per MID")
    retained=defaultdict(list)
    out=[]
    for ex,rsid in zip(table,sorted(records)):
        row=records[rsid]
        um=table[ex]
        nm=Decimal(row[9])
        labels=sorted(map(int,re.findall(r"US20240287079,\s*Example\s+(\d+)\b",row[5],re.I)))
        require(labels and set(labels)<=set(table), f"Invalid original example labels for {rsid}")
        mid=int(row[4])
        label_values=[k for k in labels if Decimal(table[k])*1000==nm]
        if len(labels)==1 and labels[0]==ex:
            evidence="single_example_label"
        elif ex in labels and label_values==[ex]:
            evidence="multiple_labels_value_resolved"
        else:
            evidence="sequence_only_no_matching_label"
        if rsid in sel:
            s=sel[rsid]
            require(s["mid"]==row[4] and Decimal(s["nM"])==nm and s["eaid"]=="12293_1"
                    and s["endpoint"]=="IC50" and s["uniprot"]=="Q96P20", f"Selection mismatch {ex}")
            retained[mid].append(nm)
        out.append(dict(example=ex,rsid=rsid,mid=mid,eaid="12293_1",patent_IC50_uM=um,
                        bindingdb_IC50_nM=str(nm),value_match=int(nm==Decimal(um)*1000),
                        ligand_example_labels="|".join(map(str,labels)),example_evidence=evidence,
                        in_panel=int(rsid in sel),
                        source_connectivity=row[3][:14]))
    require(set(retained)==set(structures_by_mid), "Median identifiers")
    for mid,obs in retained.items():
        require(median(obs)==Decimal(structures_by_mid[mid]["nM"]), f"Median discrepancy {mid}")
    summary=dict(
        patent=DOC+"A1",table=3,url=URL,accessed="2026-12-15",
        international_publication="WO2023032987A1",US_publication_date="2024-08-29",
        assay=assay[0][2],readout="THP1-Null cell inhibition of IL-1 beta production",accession="Q96P20",
        BindingDB_entry_DOI="10.7270/Q2TM7GG0",BindingDB_assay="12293_1",
        patent_examples=len(source),single_dose_percentages_excluded=len(source)-len(table),
        numerical_IC50=len(table),mapped_unique_rsids=len(mapped),mids=len({r["mid"] for r in out}),
        value_discrepancy_in_rsid_order=[r["example"] for r in out if not r["value_match"]],
        example_evidence=dict(Counter(r["example_evidence"] for r in out)),
        unconfirmed_example_labels=[r["example"] for r in out if r["example_evidence"].startswith("sequence_only")],
        excluded_example_numbers=[r["example"] for r in out if not r["in_panel"]],
        selected_observations=len(sel),selected_monomers=len(retained),
        repeated_mids_and_nM={mid:sorted(map(float,vals)) for mid,vals in retained.items() if len(vals)>1})
    output.mkdir(parents=True,exist_ok=True)
    with (output/"NLRP3_check.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    report=json.dumps(summary,indent=2,ensure_ascii=False)
    (output/"NLRP3_check.json").write_text(report+"\n",encoding="utf-8")
    print(report)
    require(not summary["value_discrepancy_in_rsid_order"], "See discrepancies")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir",type=Path,default=HERE.parent.parent/"data"/"BindingDB_202612")
    parser.add_argument("--selected",type=Path,default=HERE.parent/"output"/"selected_rows.csv.gz")
    parser.add_argument("--structures",type=Path,default=HERE.parent/"output"/"patent_structures.csv.gz")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    check(args.raw_dir,args.selected,args.structures,args.out)

