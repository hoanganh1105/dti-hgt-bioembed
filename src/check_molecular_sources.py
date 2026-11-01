"""Check molecular lookup identity, caching, concurrency, and query bounds offline."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from utils import molecular_sources as sources
from utils.xai import find_protein_structure


class Response:
    """Provide a bounded HTTP fixture."""

    def __init__(self, url, record):
        self.url = url
        self.content = record if isinstance(record, bytes) else json.dumps(record).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def geturl(self):
        return self.url

    def read(self, limit):
        return self.content[:limit]


class MolecularLookupChecks(unittest.TestCase):
    """Verify provider results cannot silently change molecular identities."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.cache = Path(self.folder.name)
        sources._FAILURES.clear()
        sources._LAST_REQUEST = 0

    def test_cid_and_name_resolve_the_same_molecule(self):
        def fetch(request, **kwargs):
            record = ({"IdentifierList": {"CID": [2244]}} if "/name/" in request.full_url else
                      {"PropertyTable": {"Properties": [{"CID": 2244, "ConnectivitySMILES": "CC(=O)Oc1ccccc1C(=O)O"}]}})
            return Response(request.full_url, record)
        with patch.object(sources, "urlopen", side_effect=fetch) as http:
            first = sources.resolve_drug_smiles("2244.0", cache_dir=self.cache)
            second = sources.resolve_drug_smiles("aspirin", cache_dir=self.cache)
            self.assertEqual(first, second)
            self.assertEqual(http.call_count, 2)
        with patch.object(sources, "urlopen", side_effect=AssertionError("Unexpected network")):
            self.assertEqual(sources.resolve_drug_smiles("2244", cache_dir=self.cache), first)

    def test_ambiguous_name_and_wrong_cid_are_rejected(self):
        with patch.object(sources, "_public_json", return_value={"IdentifierList": {"CID": [1, 2]}}):
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                sources.resolve_drug_smiles("ambiguous", cache_dir=self.cache)
        with patch.object(sources, "_public_json", return_value={"PropertyTable": {"Properties": [{"CID": 2, "ConnectivitySMILES": "CCO"}]}}):
            with self.assertRaisesRegex(ValueError, "mismatched"):
                sources.resolve_drug_smiles("1", cache_dir=self.cache)

    def test_invalid_identifiers_do_not_query(self):
        with patch.object(sources, "urlopen", side_effect=AssertionError("Unexpected network")):
            for value in ("", "NaN", "protein name", "../../P00918"):
                with self.assertRaises(ValueError):
                    sources.resolve_protein_sequence(value, cache_dir=self.cache)
            for value in ("", "0", "2.3", "x" * 161):
                with self.assertRaises(ValueError):
                    sources.resolve_drug_smiles(value, cache_dir=self.cache)

    def test_failure_cache_prevents_repeated_queries(self):
        error = HTTPError("https://rest.uniprot.org", 404, "Missing", {}, None)
        with patch.object(sources, "urlopen", side_effect=error) as http:
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "No record"):
                    sources.resolve_protein_sequence("P99999", cache_dir=self.cache)
            self.assertEqual(http.call_count, 1)
        self.assertFalse(list(self.cache.glob("*.json")))

    def test_concurrent_identical_requests_download_once(self):
        url = "https://rest.uniprot.org/uniprotkb/P00918.json"
        response = {"primaryAccession": "P00918", "sequence": {"value": "ACDEFGHIKLMNPQRSTVWY"}}
        with patch.object(sources, "urlopen", side_effect=lambda request, **kwargs: Response(url, response)) as http:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: sources.resolve_protein_sequence("P00918", cache_dir=self.cache), range(4)))
            self.assertEqual(http.call_count, 1)
            self.assertTrue(all(result == results[0] for result in results))

    def test_isoform_sequence_is_exact_and_primary_redirect_is_rejected(self):
        fasta = b">sp|P00533-2|EGFR_HUMAN\nACDEFGHIKLMNPQRSTVWY\n"
        with patch.object(sources, "urlopen", side_effect=lambda request, **kwargs: Response(request.full_url, fasta)):
            self.assertEqual(sources.resolve_protein_sequence("P00533-2", cache_dir=self.cache)["id"], "P00533-2")
        with patch.object(sources, "_public_json", return_value={"primaryAccession": "P00918", "sequence": {"value": "ACDEFGHIKLMNPQRSTVWY"}}):
            with self.assertRaisesRegex(ValueError, "primary accession"):
                sources.resolve_protein_sequence("P00533", cache_dir=self.cache)

    def test_oversized_metadata_is_rejected(self):
        with patch.object(sources, "urlopen", side_effect=lambda request, **kwargs: Response(request.full_url, b"x" * (1024 * 1024 + 1))):
            with self.assertRaises(ValueError):
                sources.resolve_protein_sequence("P00918", cache_dir=self.cache)
        self.assertFalse(list(self.cache.glob("*.json")))

    def test_malformed_nested_records_fail_cleanly(self):
        with patch.object(sources, "_public_json", return_value={"PropertyTable": {"Properties": [None]}}):
            with self.assertRaises(ValueError):
                sources.resolve_drug_smiles("2244", cache_dir=self.cache)
        with patch.object(sources, "_public_json", return_value={"primaryAccession": "P00533", "sequence": None}):
            with self.assertRaises(ValueError):
                sources.resolve_protein_sequence("P00533", cache_dir=self.cache)

    def test_structure_search_download_count_and_deadline(self):
        requests = []
        def fetch(url, **kwargs):
            requests.append(url)
            self.assertLessEqual(kwargs["timeout"], 8)
            if "search.rcsb.org" in url:
                return json.dumps({"result_set": [{"identifier": identity} for identity in ("1CA2", "12CA", "3HS4", "1M17")]}).encode()
            return b""
        with patch("utils.xai._structure_http_bytes", side_effect=fetch):
            with self.assertRaisesRegex(ValueError, "No verified 3D"):
                find_protein_structure("P00533", "A" * 1210, max_pdb_candidates=2)
        self.assertEqual(sum("files.rcsb.org" in url for url in requests), 2)
        self.assertEqual(len(requests), 4)
        with patch("time.monotonic", side_effect=[0, 31, 32]), patch("utils.xai._structure_http_bytes") as http:
            with self.assertRaisesRegex(ValueError, "timed out"):
                find_protein_structure("P00533", "A" * 1210, timeout=30)
            http.assert_not_called()


if __name__ == "__main__":
    unittest.main()
