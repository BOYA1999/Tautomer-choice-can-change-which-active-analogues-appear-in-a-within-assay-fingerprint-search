"""Search a single assay panel. Scoring, selection and label evaluation are separate."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from math import isfinite
import re

from rdkit import DataStructs, rdBase

from ._version import __version__
from .chemistry import fingerprint, prepare
from .ranking import check_id, compare_rankings


def _positive(x, field, optional=False):
    if optional and x is None:
        return None
    try:
        v = Decimal(str(x))
        if v.is_finite() and v > 0 and isfinite(float(v)) and float(v) > 0:
            return v
    except (ValueError, TypeError, InvalidOperation, OverflowError):
        pass
    raise ValueError(f"{field} requires a finite positive number without inequalities")


@dataclass(frozen=True)
class Compound:
    """One registration. nm is a positive concentration in nM, or None if unknown."""
    id: str
    smiles: str
    nm: float | str | Decimal | None = None


@dataclass(frozen=True)
class _Entry:
    id: str
    parent: str
    canonical: str
    achiral: str
    source_block: str
    nm: Decimal | None
    metadata: dict


def _raw(compound):
    if not isinstance(compound, Compound):
        raise TypeError("Expected Compound(id, smiles, nm=None)")
    cid = check_id(compound.id)
    value = _positive(compound.nm, f"{cid} nm", True)
    try:
        info = prepare(compound.smiles)
    except ValueError as exc:
        raise ValueError(f"Invalid SMILES for {cid}: {exc}") from exc
    return _Entry(cid, info.parent, info.canonical, info.achiral, info.source_block,
                  value, asdict(info))


def _prepared(r):
    """Trust chemistry from a curated, prestandardised archive."""
    keys = ('id', 'parent', 'canonical', 'achiral', 'source_block')
    if not isinstance(r, Mapping) or not all(isinstance(r.get(k), str) and r[k].strip()
                                              for k in keys):
        raise ValueError("Prepared rows need nonempty id, parent, canonical, achiral, source_block")
    cid = check_id(r['id'])
    if not re.fullmatch('[A-Z]{14}', r['source_block']):
        raise ValueError(f"{cid}: source_block must be a 14-letter InChIKey block")
    return _Entry(cid, r['parent'], r['canonical'], r['achiral'], r['source_block'],
                  _positive(r.get('nm'), f"{cid} nm", True), {})


def _id_order(s):
    match = re.fullmatch(r'(.*?)([0-9]+)', s)
    if match:
        return match[1], 1, int(match[2]), s
    return s, 0, 0, s


def _as_float(v):
    return float(v) if v is not None else None


def _outcome(ids, nm, hits, active, has_query):
    known = [nm[i] for i in ids if nm[i] is not None]
    good = [i for i in ids if i in hits]
    complete = len(known) == len(ids)
    return dict(hit=True if good else (False if has_query and complete else None),
                hit_ids=good, best_nm=_as_float(min(known, default=None)),
                active_count=sum(i in active for i in ids) if complete else None,
                measured_count=len(known), complete=complete)


def _metrics(order, scores, size):
    v = scores[order[size - 1]]
    gap = v - scores[order[size]] if len(order) > size else None
    near = sum(abs(scores[i] - v) <= 0.01 + 1e-12 for i in order) - 1
    return gap, near


class ReviewIndex:
    """Reusable canonical ECFP4 index for one chemically and biologically comparable panel.

    Registrations with different IDs are retained, except query equivalents.
    Always create a separate index for each assay and endpoint.
    """

    def __init__(self, compounds: Iterable[Compound]):
        self._build(_raw(c) for c in compounds)

    @classmethod
    def from_prepared(cls, records: Iterable[Mapping]) -> ReviewIndex:
        """Expert replay interface. Caller supplies mutually consistent prepared structures.

        Expects mappings with id, parent, canonical, achiral, source_block, optional nm.
        No standardisation or identity verification is done in this path.
        """
        obj = cls.__new__(cls)
        obj._build(_prepared(r) for r in records)
        return obj

    def _build(self, entries):
        data = {}
        for e in entries:
            if e.id in data:
                raise ValueError(f"Duplicate registration ID: {e.id}")
            data[e.id] = e
        if not data:
            raise ValueError("Empty compound library")
        self._rows = sorted(data.values(), key=lambda e: _id_order(e.id))
        self._pos = {e.id: i for i, e in enumerate(self._rows)}
        self._fps = [fingerprint(e.canonical) for e in self._rows]
        self._nm = {e.id: e.nm for e in self._rows}
        self._limited = sum(e.metadata.get("enumeration_status", "Completed") != "Completed"
                            for e in self._rows)

    @property
    def ids(self) -> tuple[str, ...]:
        """Registration IDs in the deterministic tie order."""
        return tuple(self._pos)

    def __len__(self):
        return len(self._rows)

    def review(self, query: str | Compound, *, k: int = 10, replace: int | None = None,
               fold: float = 10, active_nm: float = 1000,
               reverse_ties: bool = False) -> dict:
        """Review a library ID or an external Compound with a new ID.

        Returns JSON-compatible rankings, boundary diagnostics and retrospective
        outcomes. Missing concentrations propagate to unknown outcomes. The fold
        test is inclusive, and smaller concentration values mean greater potency.
        """
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        if replace is not None and (type(replace) is not int or not 0 <= replace <= k):
            raise ValueError("replace must be an integer from 0 to k")
        if type(reverse_ties) is not bool:
            raise ValueError("reverse_ties must be a boolean")
        factor = _positive(fold, 'fold')
        if factor <= 1:
            raise ValueError("fold must be greater than one")
        threshold = _positive(active_nm, 'active_nm')
        if isinstance(query, Compound):
            if query.id in self._pos:
                raise ValueError("External query ID already exists. Pass its ID alone or use a new ID")
            e, self_pos = _raw(query), None
        else:
            if check_id(query) not in self._pos:
                raise KeyError(f"Unknown query ID: {query}")
            self_pos = self._pos[query]
            e = self._rows[self_pos]

        pf = fingerprint(e.parent)
        cf = self._fps[self_pos] if self_pos is not None else fingerprint(e.canonical)
        changed = pf != cf
        sp = DataStructs.BulkTanimotoSimilarity(pf, self._fps)
        sc = DataStructs.BulkTanimotoSimilarity(cf, self._fps) if changed else sp
        unique = None if self_pos is None else all(
            scores[self_pos] == max(scores) and scores.count(scores[self_pos]) == 1
            for scores in (sp, sc))
        # Both raw source connectivity and stereo-stripped canonical identity matter.
        eligible = [i for i, a in enumerate(self._rows)
                    if a.source_block != e.source_block and a.achiral != e.achiral]
        if not eligible:
            raise ValueError(f"No eligible analogue for {e.id} after identity exclusions")
        if reverse_ties:
            eligible.reverse()
        p = sorted(eligible, key=sp.__getitem__, reverse=True)
        c = sorted(eligible, key=sc.__getitem__, reverse=True) if changed else p
        size = min(k, len(eligible))
        def top(o):
            return [self._rows[j].id for j in o[:size]]
        result = compare_rankings(top(p), top(c), replace=min(size, 2 if replace is None else replace))
        gap_p, near_p = _metrics(p, sp, size)
        gap_c, near_c = _metrics(c, sc, size) if changed else (gap_p, near_p)
        # Equal-depth single rankings are the control for extra union review slots.
        budget = len(result["union"])
        result['extended_p'] = [self._rows[j].id for j in p[:budget]]
        result['extended_c'] = [self._rows[j].id for j in c[:budget]]
        # Only here do we use the activity labels.
        known = {self._rows[i].id: self._rows[i].nm for i in eligible
                 if self._rows[i].nm is not None}
        hits = {i for i, v in known.items() if v * factor <= e.nm} if e.nm is not None else set()
        active = {i for i, v in known.items() if v <= threshold}
        available = True if hits else (False if e.nm is not None and len(known) == len(eligible) else None)
        strategies = ('parent', 'canonical', 'union', 'fixed_p', 'fixed_c',
                      'adaptive_p', 'adaptive_c', 'extended_p', 'extended_c')
        outcomes = {name: _outcome(result[name], self._nm, hits, active, e.nm is not None)
                    for name in strategies}
        hp, hc = (outcomes[n]['hit'] for n in ('parent', 'canonical'))
        discordant = (hp != hc) if hp is not None and hc is not None else None
        diff = set(result['parent_only'] + result['canonical_only'])
        active_change = True if active & diff else (False if diff <= known.keys() else None)
        # Avoid reporting "no change in actives" on a wholly unlabelled panel.
        if not known:
            active_change = None
        candidates = []
        rp = {i: r for r, i in enumerate(p, 1)}
        rc = {i: r for r, i in enumerate(c, 1)} if changed else rp
        for cid in result['union']:
            i = self._pos[cid]
            a = self._rows[i]
            candidates.append(dict(id=cid, smiles=a.canonical, nm=_as_float(a.nm),
                                   rank_p=rp[i], rank_c=rc[i], score_p=sp[i], score_c=sc[i]))
        warnings = []
        if (k != 10 or result["replace"] != 2 or factor != 10 or threshold != 1000):
            warnings.append("Non-default review parameters. Interpret comparisons in this setting.")
        if size < k:
            warnings.append(f"Only {size} distinct eligible registrations. Rankings were shortened.")
        if unique is False:
            warnings.append("At least one drawing did not rank the query uniquely first.")
        if gap_p == 0 or gap_c == 0:
            warnings.append("A cutoff tie can affect membership. Repeat with reversed tie order.")
        if self._limited or e.metadata.get("enumeration_status", "Completed") != "Completed":
            warnings.append("A tautomer enumeration limit was reached. Check standardisation.")
        if not e.metadata:
            warnings.append("Trusted prepared records. Chemical annotations were not recomputed.")
        elif e.metadata.get('parent_key') != e.metadata.get('canonical_key'):
            warnings.append("The two query drawings have different full standard InChIKeys.")
        if len(known) < len(eligible) or e.nm is None:
            warnings.append("Incomplete measurements. Null means unknown. Best values cover measured entries only.")
        result.update(version=__version__, rdkit_version=rdBase.rdkitVersion,
                      k=k, query_id=e.id, query_nm=_as_float(e.nm),
                      parent_smiles=e.parent, canonical_smiles=e.canonical,
                      parent_key=e.metadata.get('parent_key', ''),
                      canonical_key=e.metadata.get('canonical_key', ''),
                      scaffold=e.metadata.get('scaffold', ''), hshift=e.metadata.get('hshift', ''),
                      query_annotations=dict(e.metadata), reverse_ties=reverse_ties,
                      fp_changed=changed, unique_first=unique,
                      query_similarity=DataStructs.TanimotoSimilarity(pf, cf),
                      eligible_count=len(p), excluded_count=len(self) - len(p),
                      gap_p=gap_p, gap_c=gap_c, near_p=near_p, near_c=near_c,
                      active_change=active_change, available=available, switch=discordant,
                      active_nm=float(threshold), fold=float(factor), outcomes=outcomes,
                      candidates=candidates, warnings=warnings)
        return result

