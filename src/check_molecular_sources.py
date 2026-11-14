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

    def test_protein_name_search_keeps_species_and_distinct_targets(self):
        rows = [{"primaryAccession": accession,
                 "proteinDescription": {"recommendedName": {"fullName": {"value": "EGF receptor"}}},
                 "organism": {"scientificName": species},
                 "genes": [{"geneName": {"value": "EGFR"}}]}
                for accession, species in [("P00533", "Homo sapiens"), ("Q01279", "Mus musculus")]]
        with patch.object(sources, "_public_json", return_value={"results": rows + [rows[0], None]}) as fetch:
            results = sources.search_proteins("EGFR", organism="Homo sapiens", cache_dir=self.cache)
        self.assertEqual([entry["id"] for entry in results], ["P00533", "Q01279"])
        self.assertEqual(results[0]["organism"], "Homo sapiens")
        self.assertEqual(results[1]["genes"], "EGFR")
        from urllib.parse import parse_qs, urlparse
        query = parse_qs(urlparse(fetch.call_args.args[0]).query)
        self.assertEqual(query["size"], ["20"])
        self.assertIn('gene:"EGFR"', query["query"][0])
        self.assertIn('organism_name:"Homo sapiens"', query["query"][0])

    def test_protein_name_search_validates_input_and_empty_results(self):
        with patch.object(sources, "_public_json", side_effect=AssertionError("Unexpected query")):
            for name in ("", "x" * 161, "EG\nFR"):
                with self.assertRaises(ValueError):
                    sources.search_proteins(name, cache_dir=self.cache)
        with patch.object(sources, "_public_json", return_value={"results": []}):
            self.assertEqual(sources.search_proteins("missing", cache_dir=self.cache), [])
        with patch.object(sources, "_public_json", return_value={"results": None}):
            with self.assertRaises(ValueError):
                sources.search_proteins("EGFR", cache_dir=self.cache)


class NameSearchChecks(unittest.TestCase):
    """Verify name search ranks real matches without inventing identities."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.cache = Path(self.folder.name)
        sources._FAILURES.clear()
        sources._LAST_REQUEST = 0
        self.index = {
            "drug": {
                "176870": {"name": "Erlotinib"},
                "2244": {"name": "Aspirin", "synonyms": ["acetylsalicylic acid"]},
                "5291": {"name": "Imatinib"},
            },
            "protein": {
                "P00533": {"name": "Epidermal growth factor receptor",
                           "genes": "EGFR", "organism": "Homo sapiens"},
                "Q01279": {"name": "Epidermal growth factor receptor",
                           "genes": "Egfr", "organism": "Mus musculus"},
                "P00918": {"name": "Carbonic anhydrase 2", "genes": "CA2",
                           "organism": "Homo sapiens"},
            },
        }

    def test_offline_search_ranks_exact_then_partial_and_fuzzy(self):
        self.assertEqual(
            [entry["id"] for entry in sources.search_local_names(self.index, "aspirin", "drug")], ["2244"])
        self.assertEqual(
            [entry["id"] for entry in sources.search_local_names(self.index, "acetylsalicylic acid", "drug")], ["2244"])
        # A misspelling still reaches the intended compound.
        self.assertEqual(
            [entry["id"] for entry in sources.search_local_names(self.index, "imitinib", "drug")], ["5291"])
        self.assertEqual(sources.search_local_names(self.index, "", "drug"), [])
        self.assertEqual(sources.search_local_names(self.index, "zzzzzzz", "drug"), [])

    def test_identifier_query_returns_only_the_entry_it_names(self):
        """A near-miss accession or CID is noise, not a suggestion."""
        # P00534 is not in the index; fuzzy neighbours must not be offered for it.
        self.assertEqual(sources.search_local_names(self.index, "P00534", "protein"), [])
        self.assertEqual(
            [entry["id"] for entry in sources.search_local_names(self.index, "P00533", "protein")], ["P00533"])
        self.assertEqual(sources.search_local_names(self.index, "176871", "drug"), [])
        self.assertEqual(
            [entry["id"] for entry in sources.search_local_names(self.index, "176870", "drug")], ["176870"])
        # Names keep their fuzzy tolerance.
        self.assertEqual(
            [entry["id"] for entry in sources.search_local_names(self.index, "imitinib", "drug")], ["5291"])

    def test_protein_search_looks_an_accession_up_directly(self):
        """A name/gene query for an accession finds nothing; query the accession."""
        row = {"primaryAccession": "P00533", "entryType": "UniProtKB reviewed (Swiss-Prot)",
               "proteinDescription": {"recommendedName": {"fullName": {"value": "EGFR"}}},
               "organism": {"scientificName": "Homo sapiens"}}
        seen = {}

        def capture(url, cache_dir, **kwargs):
            seen["url"] = url
            return {"results": [row]}

        with patch.object(sources, "_public_json", side_effect=capture):
            found = sources.search_proteins("p00533", organism="Mus musculus", cache_dir=self.cache)
        self.assertEqual([entry["id"] for entry in found], ["P00533"])
        self.assertIn("accession%3AP00533", seen["url"])
        # The species filter must not exclude the entry the accession names.
        self.assertNotIn("organism_name%3A", seen["url"])
        with patch.object(sources, "_public_json", side_effect=capture):
            sources.search_proteins("EGFR", organism="Homo sapiens", cache_dir=self.cache)
        self.assertIn("protein_name", seen["url"])

    def test_offline_protein_search_filters_species_and_matches_gene(self):
        human = sources.search_local_names(self.index, "EGFR", "protein", organism="Homo sapiens")
        self.assertEqual([entry["id"] for entry in human], ["P00533"])
        both = sources.search_local_names(self.index, "epidermal growth factor receptor", "protein")
        self.assertEqual(sorted(entry["id"] for entry in both), ["P00533", "Q01279"])
        self.assertEqual(sources.search_local_names(self.index, "EGFR", "protein", organism="Danio rerio"), [])

    def test_offline_search_never_queries_the_network(self):
        with patch.object(sources, "urlopen", side_effect=AssertionError("Unexpected network")):
            self.assertTrue(sources.search_local_names(self.index, "erlotinib", "drug"))

    def test_name_index_rejects_malformed_files(self):
        path = self.cache / "names.json"
        self.assertEqual(sources.load_name_index(path), {"drug": {}, "protein": {}})
        path.write_text("not json", encoding="utf-8")
        self.assertEqual(sources.load_name_index(path), {"drug": {}, "protein": {}})
        path.write_text('{"drug": [1], "protein": {"P00918": {"name": "CA2"}}}', encoding="utf-8")
        self.assertEqual(sources.load_name_index(path), {"drug": {}, "protein": {"P00918": {"name": "CA2"}}})

    def test_drug_search_returns_distinct_titled_candidates(self):
        def fetch(url, cache_dir, **kwargs):
            if "name_type=complete" in url:
                return {"IdentifierList": {"CID": [5291]}}
            if "name_type=word" in url:
                return {"IdentifierList": {"CID": [5291, 123596]}}
            return {"PropertyTable": {"Properties": [
                {"CID": 5291, "Title": "Imatinib", "ConnectivitySMILES": "CC1=C(C=C(C=C1)N)N"},
                {"CID": 123596, "Title": "Imatinib mesylate", "ConnectivitySMILES": "CS(=O)(=O)O"},
            ]}}
        with patch.object(sources, "_public_json", side_effect=fetch):
            results = sources.search_drugs("imatinib", cache_dir=self.cache)
        self.assertEqual([entry["id"] for entry in results], ["5291", "123596"])
        self.assertEqual(results[0]["name"], "Imatinib")

    def test_drug_search_accepts_a_cid_without_a_name_query(self):
        with patch.object(sources, "_public_json", return_value={"PropertyTable": {"Properties": [
            {"CID": 2244, "Title": "Aspirin", "ConnectivitySMILES": "CC(=O)OC1=CC=CC=C1C(=O)O"}]}}) as fetch:
            results = sources.search_drugs("2244.0", cache_dir=self.cache)
        self.assertEqual(results, [{"id": "2244", "name": "Aspirin",
                                    "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O", "source": "PubChem"}])
        self.assertEqual(fetch.call_count, 1)

    def test_drug_search_rejects_unusable_queries_without_network(self):
        with patch.object(sources, "urlopen", side_effect=AssertionError("Unexpected network")):
            for value in ("", "x" * 161, "a\nb"):
                with self.assertRaises(ValueError):
                    sources.search_drugs(value, cache_dir=self.cache)

    def test_mismatched_property_rows_are_dropped(self):
        with patch.object(sources, "_public_json", return_value={"PropertyTable": {"Properties": [
            {"CID": 999, "Title": "Other compound", "ConnectivitySMILES": "C"}]}}):
            self.assertEqual(sources.search_drugs("2244", cache_dir=self.cache), [])

    def test_protein_search_lists_reviewed_entries_first(self):
        rows = [
            {"primaryAccession": "A0A0A0A0A1", "entryType": "UniProtKB unreviewed (TrEMBL)",
             "proteinDescription": {"submissionNames": [{"fullName": {"value": "EGFR fragment"}}]},
             "organism": {"scientificName": "Homo sapiens"}},
            {"primaryAccession": "P00533", "entryType": "UniProtKB reviewed (Swiss-Prot)",
             "proteinDescription": {"recommendedName": {"fullName": {"value": "EGF receptor"}}},
             "organism": {"scientificName": "Homo sapiens"},
             "genes": [{"geneName": {"value": "EGFR"}}]},
        ]
        with patch.object(sources, "_public_json", return_value={"results": rows}):
            results = sources.search_proteins("EGFR", cache_dir=self.cache)
        self.assertEqual([entry["id"] for entry in results], ["P00533", "A0A0A0A0A1"])

    def test_build_name_index_batches_and_resumes(self):
        out = self.cache / "entity_names.json"
        mappings = {"drug": {"2244.0": 0, "5291.0": 1, "NaN": 2},
                    "protein": {"P00533": 0, "NaN": 1}}
        calls = []

        def fetch(url, cache_dir, **kwargs):
            calls.append(url)
            if "pubchem" in url:
                return {"PropertyTable": {"Properties": [
                    {"CID": 2244, "Title": "Aspirin", "ConnectivitySMILES": "C"},
                    {"CID": 5291, "Title": "Imatinib", "ConnectivitySMILES": "C"}]}}
            return {"results": [{"primaryAccession": "P00533",
                                 "proteinDescription": {"recommendedName": {"fullName": {"value": "EGF receptor"}}},
                                 "organism": {"scientificName": "Homo sapiens"},
                                 "genes": [{"geneName": {"value": "EGFR"}}]}]}

        with patch.object(sources, "_public_json", side_effect=fetch):
            index = sources.build_name_index(mappings, out, cache_dir=self.cache, progress=lambda message: None)
        self.assertEqual(len(calls), 2)
        self.assertEqual(index["drug"]["2244"]["name"], "Aspirin")
        self.assertEqual(index["protein"]["P00533"]["genes"], "EGFR")
        self.assertEqual(sources.load_name_index(out), index)
        # A resumed build re-fetches nothing that the stored index already holds.
        with patch.object(sources, "_public_json", side_effect=AssertionError("Unexpected query")):
            sources.build_name_index(mappings, out, cache_dir=self.cache, progress=lambda message: None)

    def test_build_name_index_abandons_a_blocked_provider_early(self):
        """A rate-limited provider must not receive every remaining batch."""
        out = self.cache / "entity_names.json"
        mappings = {"drug": {f"{cid}.0": cid for cid in range(1, 1001)}, "protein": {}}
        with patch.object(sources, "_public_json", side_effect=ValueError("blocked")) as fetch:
            index = sources.build_name_index(mappings, out, cache_dir=self.cache,
                                             progress=lambda message: None, give_up_after=3)
        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(index["drug"], {})
        # Whatever was already stored is still written out for the next run.
        self.assertTrue(out.is_file())

    def test_build_name_index_resets_the_failure_streak_after_a_success(self):
        out = self.cache / "entity_names.json"
        mappings = {"drug": {f"{cid}.0": cid for cid in range(1, 401)}, "protein": {}}
        results = [ValueError("blocked"), ValueError("blocked"),
                   {"PropertyTable": {"Properties": [{"CID": 300, "Title": "Three", "ConnectivitySMILES": "C"}]}},
                   ValueError("blocked")]

        def fetch(url, cache_dir, **kwargs):
            outcome = results.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch.object(sources, "_public_json", side_effect=fetch) as http:
            index = sources.build_name_index(mappings, out, cache_dir=self.cache,
                                             progress=lambda message: None, give_up_after=3)
        self.assertEqual(http.call_count, 4)
        self.assertEqual(index["drug"], {"300": {"name": "Three"}})

    def test_build_name_index_survives_provider_failures(self):
        out = self.cache / "entity_names.json"
        with patch.object(sources, "_public_json", side_effect=ValueError("provider down")):
            index = sources.build_name_index({"drug": {"2244.0": 0}, "protein": {"P00533": 0}},
                                             out, cache_dir=self.cache, progress=lambda message: None)
        self.assertEqual(index, {"drug": {}, "protein": {}})
        self.assertTrue(out.is_file())


if __name__ == "__main__":
    unittest.main()
