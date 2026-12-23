"""Label-free comparison of two ranked lists of registration IDs."""
from collections.abc import Iterable


def check_id(value: str) -> str:
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or not value.isprintable()):
        raise ValueError("IDs must be nonempty printable strings without surrounding spaces")
    return value


def _list(ids: Iterable[str]) -> list[str]:
    if isinstance(ids, (str, bytes, set, frozenset)):
        raise ValueError("Pass an ordered sequence of IDs")
    values = [check_id(z) for z in ids]
    if len(set(values)) != len(values):
        raise ValueError("Each ranking must contain distinct IDs")
    return values


def _merge(start, other, shared, replace):
    keep = start[:len(start) - replace]
    protected = set(keep)
    fixed = keep + [z for z in other if z not in protected][:replace]
    d = len(start) - len(shared)
    exclusive = sorted((rank, direction, z)
                       for direction, ids in enumerate((start, other))
                       for rank, z in enumerate(ids) if z not in shared)
    chosen = shared | {z for _, _, z in exclusive[:d]}
    adaptive = ([z for z in start if z in chosen]
                + [z for z in other if z in chosen and z not in shared])
    return fixed, adaptive, bool(d and exclusive[d - 1][0] == exclusive[d][0])


def compare_rankings(parent: Iterable[str], canonical: Iterable[str], *,
                     replace: int | None = None) -> dict:
    """Compare two equal-depth rankings, with no labels or molecular inputs.

    'fixed_p' starts from the parent list, 'fixed_c' from the canonical list.
    Adaptive selections protect common IDs, then take the best exclusive
    ranks, preferring the starting list on ties. Union order is parent first.
    The returned order of a merged set is for display, not a new similarity.
    """
    p, c = _list(parent), _list(canonical)
    if not p or len(p) != len(c):
        raise ValueError("Provide two nonempty rankings of equal length")
    if replace is None:
        replace = min(2, len(p))
    if type(replace) is not int or not 0 <= replace <= len(p):
        raise ValueError("replace must be an integer between zero and ranking depth")
    shared = set(p) & set(c)
    fp, ap, tie = _merge(p, c, shared, replace)
    fc, ac, _ = _merge(c, p, shared, replace)
    po = [i for i in p if i not in shared]
    co = [i for i in c if i not in shared]
    return dict(size=len(p), replace=replace, parent=p, canonical=c,
                union=p + co, common=[i for i in p if i in shared],
                parent_only=po, canonical_only=co, turnover=len(po),
                fixed_p=fp, fixed_c=fc, adaptive_p=ap, adaptive_c=ac,
                adaptive_rank_tie=tie)

