"""Render a ReviewIndex result as an offline, printable HTML document."""
from __future__ import annotations

from base64 import b64encode
from html import escape

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


def _text(value) -> str:
    return escape(str(value), quote=True)


def _num(value) -> str:
    return "Unknown" if value is None else _text(f"{float(value):.8g}")


def _status(value) -> str:
    return "Unknown" if value is None else ("Yes" if value else "No")


def _parse(smiles: str):
    parser = Chem.SmilesParserParams()
    parser.allowCXSMILES = False
    parser.parseName = False
    return Chem.MolFromSmiles(smiles, parser)


def _pair(p, c) -> None:
    """If both drawings have identical connectivity, reuse the parent layout."""
    if p is None or c is None or not p.GetNumAtoms():
        return
    if p.GetNumAtoms() != c.GetNumAtoms() or p.GetNumBonds() != c.GetNumBonds():
        return
    try:
        skeleton = Chem.RWMol(p)
        for atom in p.GetAtoms():
            pattern = Chem.AtomFromSmarts(f"[#{atom.GetAtomicNum()}]")
            skeleton.ReplaceAtom(atom.GetIdx(), pattern)
        for bond in p.GetBonds():
            skeleton.ReplaceBond(bond.GetIdx(), Chem.BondFromSmarts("~"))
        match = c.GetSubstructMatch(skeleton)
        if match:
            rdDepictor.Compute2DCoords(p)
            rdDepictor.GenerateDepictionMatching2DStructure(c, p, list(enumerate(match)))
    except (RuntimeError, ValueError):
        # Alignment is cosmetic. An independent depiction still conveys the graph.
        c.RemoveAllConformers()


def _drawing(mol, label: str) -> str:
    if mol is not None and mol.GetNumAtoms():
        try:
            drawer = rdMolDraw2D.MolDraw2DSVG(540, 210)
            opts = drawer.drawOptions()
            opts.includeMetadata = False
            opts.padding = 0.055
            opts.maxFontSize = 27
            opts.updateAtomPalette({
                6: (0.10, 0.17, 0.22),
                7: (0.02, 0.33, 0.61),
                8: (0.77, 0.22, 0.09),
                16: (0.60, 0.39, 0.04),
            })
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            data = b64encode(drawer.GetDrawingText().encode("utf-8")).decode("ascii")
            return f'<img alt="{_text(label)}" src="data:image/svg+xml;base64,{data}">'
        except (ValueError, RuntimeError):
            pass
    return '<p class="warning">Structure depiction unavailable. See SMILES below.</p>'


def _gap(value) -> str:
    if value is None:
        return "No next candidate"
    return "Tie at cutoff" if value == 0 else _num(value)


def _queries(r: dict) -> str:
    p = _parse(r["parent_smiles"])
    c = _parse(r["canonical_smiles"])
    _pair(p, c)
    cells = []
    for m, name, letter in [(p, "parent", "P"), (c, "canonical", "C")]:
        title = "Prepared parent" if name == "parent" else "Canonical tautomer"
        cells.append(
            f'<article class="{name}"><h3>{letter} &nbsp; {_text(title)}</h3>'
            f'{_drawing(m, title)}'
            f'<code>{_text(r[name + "_smiles"])}</code>'
            f'<small>InChIKey &nbsp; {_text(r[name + "_key"] or "Unavailable")}</small>'
            f'<p>Gap &nbsp; <b>{_gap(r["gap_" + letter.lower()])}</b>'
            f' &emsp; Nearby &nbsp; <b>{_num(r["near_" + letter.lower()])}</b></p></article>'
        )
    return '<div class="pair">' + "".join(cells) + "</div>"


def _outcomes(r: dict) -> str:
    labels = [
        ("parent", "Parent (P)"), ("canonical", "Canonical (C)"),
        ("fixed_p", "Fixed from P"), ("fixed_c", "Fixed from C"),
        ("adaptive_p", "Adaptive from P"), ("adaptive_c", "Adaptive from C"),
        ("union", "Union"), ("extended_p", "Extended P"), ("extended_c", "Extended C"),
    ]
    rows = []
    for key, label in labels:
        if key not in r["outcomes"]:
            continue
        o = r["outcomes"][key]
        measured = o.get("measured_count")
        if measured is None:
            chosen = set(r[key])
            measured = sum(a["nm"] is not None and a["id"] in chosen for a in r["candidates"])
        ids = ", ".join(map(_text, o["hit_ids"])) or ("Unknown" if o["hit"] is None else "—")
        rows.append(
            f'<tr><th scope="row">{label}</th><td>{_num(measured)} / {len(r[key])}</td>'
            f'<td>{_num(o["active_count"])}</td><td>{_num(o["best_nm"])}</td>'
            f'<td>{_status(o["hit"])}</td><td class="ids">{ids}</td></tr>'
        )
    return (
        '<div class="scroll"><table class="outcomes"><thead><tr><th>List</th><th>Measured / size</th>'
        '<th>Active</th><th>Best nM</th><th>Hit</th><th class="ids">Qualifying IDs</th>'
        '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>'
    )


def _matrix(r: dict, rows: list[dict]) -> str:
    positions = [
        {cid: i for i, cid in enumerate(r[name], 1)}
        for name in ("fixed_p", "fixed_c", "adaptive_p", "adaptive_c")
    ]
    table = []
    for a in rows:
        cid = a["id"]
        ranks = []
        for tag in ("p", "c"):
            rank = a["rank_" + tag]
            css = "in-" + tag if rank <= r["size"] else "out"
            ranks.append(f'<td class="{css}">{_num(rank)}</td><td>{_text(format(a["score_" + tag], ".4f"))}</td>')
        membership = "".join(f'<td>{pos.get(cid, "—")}</td>' for pos in positions)
        table.append(
            f'<tr><th scope="row">{_text(cid)}</th>{"".join(ranks)}'
            f'<td>{_num(a["nm"])}</td>{membership}</tr>'
        )
    return (
        '<div class="scroll"><table class="matrix"><thead><tr><th>Candidate ID</th>'
        '<th>P rank</th><th>P score</th><th>C rank</th><th>C score</th><th>nM</th>'
        '<th>F·P</th><th>F·C</th><th>A·P</th><th>A·C</th></tr></thead>'
        '<tbody>' + "".join(table) + '</tbody></table></div>'
    )


def _differences(r: dict, rows: list[dict]) -> str:
    cards = []
    for tag, other in [("p", "c"), ("c", "p")]:
        for a in sorted(rows, key=lambda v: v["rank_" + tag]):
            if a["rank_" + tag] > r["size"] or a["rank_" + other] <= r["size"]:
                continue
            cards.append(
                f'<article class="in-{tag}"><h3>{tag.upper()} only &nbsp; {_text(a["id"])}</h3>'
                f'{_drawing(_parse(a["smiles"]), "Indexed structure of " + str(a["id"]))}'
                f'<p>P rank <b>{_num(a["rank_p"])}</b> &emsp; C rank <b>{_num(a["rank_c"])}</b>'
                f' &emsp; nM <b>{_num(a["nm"])}</b></p><code>{_text(a["smiles"])}</code></article>'
            )
    if not cards:
        return '<p>Both lists contain the same IDs. Their internal order can still differ.</p>'
    return (
        '<h2>Structures exclusive to one shortlist</h2>'
        '<p>Each structure is shown as indexed. The label identifies the query drawing that retrieved it.</p>'
        '<div class="cards">' + "".join(cards) + '</div>'
    )


_STYLE = """
*{box-sizing:border-box}
:root{--ink:#172d39;--sub:#455d66;--hair:#bcccd0;--p:#79511f;--c:#006883}
body{margin:auto;max-width:1100px;padding:2.4rem;color:var(--ink);font:16px/1.46 system-ui,sans-serif;
     font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
header{border-top:4px solid var(--ink);padding-top:1rem}
.kicker{letter-spacing:.13em;text-transform:uppercase;font-weight:700;color:var(--c);font-size:.77em}
.demo{display:inline-block;color:#97411d;letter-spacing:.06em;margin-left:1em;border:1px solid;padding:.05em .5em}
h1,h2{font-family:Georgia,serif;line-height:1.14;margin:.42em 0}
h1{font-size:2.1em}
h2{margin-top:1.3em;font-size:1.5em}
h3{margin:0;font-size:1em}
p{margin:.4em 0}
.lead{font-size:1.08em}
small,.note,footer{display:block;color:var(--sub);font-size:.85em}
.warning{color:#713e14;border-left:3px solid #ae6235;padding-left:.75em;font-size:.9em}
.pair,.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.55rem;margin:1.3rem 0 .5rem}
.parent,.in-p{color:var(--p)}
.canonical,.in-c{color:var(--c)}
article{border-top:2px solid;padding-top:.6em;min-width:0;break-inside:avoid}
article p{color:var(--ink);font-size:.88em}
img{display:block;width:100%;height:auto;max-height:210px;object-fit:contain}
code{display:block;color:var(--ink);font: .83em/1.35 Consolas,monospace;overflow-wrap:anywhere;margin:.3em 0}
.scroll{overflow-x:auto;margin:.72em 0}
table{border-collapse:collapse;font-size:.88em;width:100%;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #d5e0e3;padding:.48em .6em}
th:first-child,.ids{text-align:left;white-space:normal;overflow-wrap:anywhere}
th:first-child{width:20%}
.ids{width:32%}
thead{background:#edf3f4;color:var(--sub)}
thead th{border-top:1.5px solid var(--sub);border-bottom:1px solid var(--hair)}
.outcomes tbody tr:nth-child(7)>*{border-top:1.5px solid var(--sub)}
.matrix td.in-p,.matrix td.in-c{font-weight:700}
.matrix td.out{color:var(--sub)}
.matrix tr:hover{background:#f2f6f7}
footer{margin-top:2.2em;border-top:1px solid var(--hair);padding-top:.65em}
@media screen and (max-width:700px){
 body{padding:1rem;font-size:15px}
 .pair,.cards{grid-template-columns:1fr}
 th:first-child{min-width:8em}
 .ids{min-width:9em}
}
@page{size:auto;margin:14mm}
@media print{
 body{padding:0;font:9pt/1.3 Arial,sans-serif;max-width:none}
 header{padding-top:2mm}
 h1{font-size:18pt}
 h2{font-size:13pt}
 h2,h3,thead{break-after:avoid}
 .pair,.cards{display:block;font-size:0;margin:3mm 0 0}
 article{display:inline-block;width:48%;margin-bottom:2mm;vertical-align:top;font-size:9pt}
 article:nth-child(odd){margin-right:4%}
 img{height:32mm}
 .scroll{overflow:visible}
 table{table-layout:fixed;font-size:8pt;white-space:normal}
 .matrix th:first-child{width:18%}
 .matrix :nth-child(2),.matrix :nth-child(4){width:8%}
 .matrix :nth-child(3),.matrix :nth-child(5){width:12%}
 .matrix :nth-child(6){width:12%}
 .outcomes th:first-child{width:17%}
 .outcomes th:nth-child(2){width:18%}
 .outcomes th:nth-child(4){width:14%}
 th,td{padding:.4em .25em}
 tr{break-inside:avoid}
 .ranks{break-before:page}
}
"""


def render_html(result: dict) -> str:
    """Build an English, self-contained HTML report from one review result.

    Accepts the JSON round trip of a result and performs no new ranking.
    The returned document contains structures and measurement values.
    """
    r = result
    qid = _text(r["query_id"])
    ordered = sorted(r["candidates"], key=lambda v: v["rank_p"])
    if r["fp_changed"]:
        sentence = "The query fingerprints differ."
    else:
        sentence = "The fingerprints match. With this fixed index and tie order the rankings coincide."
    if r["turnover"]:
        unit = "ID" if r["turnover"] == 1 else "IDs"
        sentence += f' Each shortlist contains {_num(r["turnover"])} {unit} absent from the other.'
    else:
        sentence += " Both shortlists have the same membership."
    if r["unique_first"] is None:
        first = "Not assessed"
    else:
        first = _status(r["unique_first"])
    warnings = "".join(f'<p class="warning">{_text(w)}</p>' for w in r["warnings"])
    order = "reversed" if r.get("reverse_ties") else "standard"
    demo = '<strong class="demo">Demo · Fictional values</strong>' if r.get("demo") else ""
    heading = f"Tautomer review · {qid}"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{heading}</title><style>{_STYLE}</style>
</head>
<body>
<header><div class="kicker">Tautomer review &nbsp; / &nbsp; ECFP4 · Tanimoto {demo}</div>
<h1>Query {qid}</h1>
<p class="lead">{sentence}</p>
<p>Requested <b>{_num(r["k"])}</b> &emsp; Eligible <b>{_num(r["eligible_count"])}</b>
&emsp; Per list <b>{_num(r["size"])}</b> &emsp; Union <b>{len(r["union"])}</b>
&emsp; Query nM <b>{_num(r["query_nm"])}</b></p></header>
{warnings}
<main>
{_queries(r)}
<p class="note">Gap is the similarity difference between the last selected candidate and the next.
Nearby counts other candidates within 0.01 of the last selected score.</p>
<p class="note">Unique self-match with both drawings &nbsp; <b>{first}</b> &emsp;
Formal hydrogen shift &nbsp; <b>{_text(r["hshift"] or "Unavailable")}</b></p>
<p class="note">Canonical scaffold &nbsp; {_text(r["scaffold"] or "Unavailable")}</p>
<h2>Retrieval by list</h2>
<p>Active IDs changed &nbsp; <b>{_status(r["active_change"])}</b> &emsp;
Hit status changed &nbsp; <b>{_status(r["switch"])}</b> &emsp;
Hit available in pool &nbsp; <b>{_status(r["available"])}</b></p>
{_outcomes(r)}
<p class="note">Active means ≤{_num(r["active_nm"])} nM. A hit has a recorded value at most
the query value divided by {_num(r["fold"])}. Best nM is the lowest recorded concentration.
Unknown indicates insufficient data. Missing values must not be interpreted as inactivity.</p>
<p class="note">Fixed draws the last {_num(r["replace"])} places from the other ranking.
Adaptive retains shared IDs and fills the remaining places by rank. Each extended list uses as many places as the union.
Recorded values support retrospective comparisons. No activity is predicted.</p>
<section class="ranks">
<h2>Candidate ranks and list positions</h2>
<p>Ranks refer to the full eligible pool. Bold ranks fall within the shortlist.
Scores are Tanimoto similarities rounded to four decimal places. Ordering uses full precision with {order} tie order.</p>
<p class="note">F and A denote fixed and adaptive selection. P and C identify the starting drawing.
The last four columns give display positions after merging. A dash indicates omission.</p>
{_matrix(r, ordered)}
{_differences(r, ordered)}
</section>
</main>
<footer>Tautomer Review {_text(r["version"])} &nbsp; / &nbsp; RDKit {_text(r["rdkit_version"])}
&nbsp; / &nbsp; Offline report</footer>
</body></html>"""

