"""Integration tests for the offline document, using illustrative compounds."""
import base64
from html import escape
from html.parser import HTMLParser
import json
import unittest
import xml.etree.ElementTree as ET

from tautomer_review import Compound, ReviewIndex, render_html


class _Inspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images = []
        self.tags = set()

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        for name, value in attrs:
            if name in {"src", "href", "srcset", "data"}:
                self.images.append(value)
            if name.startswith("on"):
                raise AssertionError("Unexpected event handler")


class TestReport(unittest.TestCase):
    def test_portable_document_and_label_escaping(self):
        label = 'Q <script>alert("x")</script> & <img src=x onerror=1>'
        index = ReviewIndex([
            Compound(label, "Oc1ccccn1", 100),
            Compound("A <tag>", "COc1ccccn1", 5),
            Compound("B", "O=c1ccc(Br)c[nH]1", 20),
        ])
        result = index.review(label, k=1)
        result["warnings"].append(label)
        result["demo"] = True
        serialized = json.dumps(result)
        html = render_html(json.loads(serialized))
        self.assertEqual(serialized, json.dumps(result))
        self.assertIn(escape(label), html)
        self.assertIn("A &lt;tag&gt;", html)
        self.assertIn("Fictional", html)
        self.assertIn("Content-Security-Policy", html)
        self.assertIn("@media print", html)
        self.assertIn("Extended P", html)
        self.assertIn("Extended C", html)
        self.assertNotIn("url(", html)
        inspect = _Inspector()
        inspect.feed(html)
        self.assertFalse(inspect.tags & {"script", "link", "object", "iframe", "tag"})
        self.assertGreater(result["turnover"], 0)
        self.assertEqual(len(inspect.images), 2 + 2 * result["turnover"])
        for image in inspect.images:
            header, raw = image.split(",", 1)
            self.assertEqual(header, "data:image/svg+xml;base64")
            svg = ET.fromstring(base64.b64decode(raw, validate=True))
            self.assertTrue(svg.tag.endswith("svg"))

    def test_missing_values_and_short_lists(self):
        result = ReviewIndex([Compound("A", "CCO")]).review(Compound("Q", "CCC"))
        doc = render_html(result)
        self.assertIn("Not assessed", doc)
        self.assertIn("No next candidate", doc)
        self.assertIn("0 / 1", doc)
        self.assertIn("Unknown", doc)
        self.assertIn("No activity is predicted", doc)
        self.assertNotIn("None", doc)
        self.assertEqual(doc.count("<img "), 2)
        for warning in result["warnings"]:
            self.assertIn(escape(warning), doc)

    def test_known_hit_with_partial_coverage(self):
        result = ReviewIndex([Compound("A", "CCO", 5), Compound("B", "CCN")]).review(
            Compound("Q", "CCC", 50), k=2, reverse_ties=True
        )
        doc = render_html(result)
        self.assertIn("1 / 2", doc)
        self.assertIn("reversed", doc)
        self.assertIn('<td>Yes</td><td class="ids">A</td>', doc)


if __name__ == "__main__":
    unittest.main()

