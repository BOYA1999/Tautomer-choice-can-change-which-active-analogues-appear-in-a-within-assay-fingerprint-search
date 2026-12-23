"""Small, self-contained regression tests for the chemical representation."""

import json
import unittest
from dataclasses import asdict

from rdkit import Chem, rdBase

from tautomer_review.chemistry import Prepared, fingerprint, prepare


class ChemistryTest(unittest.TestCase):
    def test_rejects_invalid_and_ambiguous_input(self):
        bad = (
            None, 1, "", "  ", "C1CC", "*", "C*", "CCO ethanol", "C\nC",
            "CCO\x00CCC", "CCO |r| water", "CC |r", "CCO |r| |r|",
        )
        for function in (prepare, fingerprint):
            for text in bad:
                with self.subTest(function=function.__name__, text=text):
                    with self.assertRaises(ValueError):
                        function(text)

    def test_atom_maps_and_cxsmiles(self):
        # Mapping indices must not affect serialization, ranking or identity.
        base = prepare("CCO")
        self.assertEqual(prepare("[CH3:0][CH2:5][OH:6]"), base)
        self.assertEqual(prepare(" CCO |r| "), base)
        self.assertEqual(fingerprint("[CH3:0][CH2:5][OH:6]"), fingerprint("CCO"))

    def test_salt_keeps_original_connectivity_block(self):
        raw = "[NH3+]CCO.[Cl-]"
        record = prepare(raw)
        self.assertEqual(record.source_block, Chem.MolToInchiKey(Chem.MolFromSmiles(raw))[:14])
        self.assertNotEqual(record.source_block, record.parent_key[:14])
        self.assertEqual(record.parent, prepare("NCCO").parent)
        self.assertEqual((record.scaffold, record.generic), ("ACYCLIC", "ACYCLIC"))
        self.assertEqual(Prepared(**json.loads(json.dumps(asdict(record)))), record)

    def test_tautomer_identity_and_fingerprints(self):
        record = prepare("Oc1ccccn1")
        self.assertTrue(record.n6 and not record.n5)
        self.assertTrue(record.same_key and record.same_block)
        self.assertEqual(record.hshift, "N-O")
        self.assertEqual(record.canonical, "O=c1cccc[nH]1")
        self.assertEqual(record.enumeration_status, "Completed")
        self.assertGreater(record.tautomer_count, 1)
        self.assertNotEqual(fingerprint(record.parent), fingerprint(record.canonical))
        self.assertEqual(fingerprint(record.canonical).GetNumBits(), 2048)
        self.assertNotEqual(record.scaffold, record.generic)

    def test_aromatic_nitrogen_shift(self):
        record = prepare("Cc1ccn[nH]1")
        self.assertTrue(record.n5 and not record.n6)
        self.assertEqual(record.hshift, "aromatic_N-N")
        self.assertEqual(prepare(record.canonical).hshift, "unchanged")

    def test_different_keys_are_preserved(self):
        record = prepare("C=C(O)C")
        self.assertNotEqual(record.parent_key, record.canonical_key)
        self.assertFalse(record.same_key or record.same_block)
        self.assertEqual(record.hshift, "C-O")

    def test_stereochemistry_is_retained_in_records_but_ignored_in_matching(self):
        a, b = "C[C@H](O)CC", "C[C@@H](O)CC"
        self.assertNotEqual(prepare(a).parent, prepare(b).parent)
        self.assertEqual(prepare(a).achiral, prepare(b).achiral)
        self.assertEqual(fingerprint(a), fingerprint(b))
        original = fingerprint(a)
        original[17] = int(not original[17])
        self.assertNotEqual(original, fingerprint(a))

    def test_truncation_and_no_global_logging_change(self):
        before = rdBase.LogStatus()
        sample = prepare("CC(=O)CC(=O)CC(=O)CC(=O)C")
        self.assertEqual(sample.enumeration_status, "MaxTautomersReached")
        self.assertEqual(sample.tautomer_count, 16)
        self.assertEqual(rdBase.LogStatus(), before)


if __name__ == "__main__":
    unittest.main()
