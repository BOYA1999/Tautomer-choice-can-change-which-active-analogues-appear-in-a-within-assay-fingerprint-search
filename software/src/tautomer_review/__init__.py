"""Inspect shortlist sensitivity to query tautomer choice."""
from ._version import __version__
from .chemistry import Prepared, prepare
from .core import Compound, ReviewIndex
from .io import read_compounds, demo
from .ranking import compare_rankings


def render_html(result: dict) -> str:
    """Render one ReviewIndex.review result as a standalone HTML page."""
    from .report import render_html as render
    return render(result)


__all__ = ["read_compounds", "demo", "Compound", "Prepared", "ReviewIndex", "compare_rankings",
           "prepare", "render_html", "__version__"]
