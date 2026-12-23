"""Centre a vector drawing of a named compound on a PyMuPDF page (all units in pt)."""
from pathlib import Path
import fitz

ART = Path(__file__).resolve().parent / "art"

def size(name, bond_pt=12):
    """Bounding rectangle dimensions at the requested median bond length."""
    with fitz.open(ART / f"{name}.pdf") as pdf:
        r = pdf[0].rect
        return r.width * bond_pt / 12., r.height * bond_pt / 12.

def fit(name, rect):
    """Maximum bond length for a drawing inscribed in the given rectangle."""
    r = fitz.Rect(rect)
    w, h = size(name, 1)
    return min(r.width / w, r.height / h)

def place(page, name, rect, bond_pt=None):
    """Insert with transparent surroundings and return its actual rectangle."""
    r = fitz.Rect(rect)
    maximum = fit(name, r)
    b = maximum if bond_pt is None else float(bond_pt)
    if b <= 0 or b > maximum + 1e-4:
        raise ValueError(f"{name}: requested {b:.3f} pt, capacity {maximum:.3f} pt")
    w, h = size(name, b)
    x, y = (r.x0 + r.x1)/2., (r.y0 + r.y1)/2.
    box = fitz.Rect(x-w/2.,y-h/2.,x+w/2.,y+h/2.)
    with fitz.open(ART / f"{name}.pdf") as pdf:
        page.show_pdf_page(box, pdf, 0, keep_proportion=True)
    return box
