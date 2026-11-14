"""Resolve public molecular identifiers with bounded, cached requests."""

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

from utils.xai import _atomic_structure_cache

_REQUEST_LOCK = threading.Lock()
_FAILURES = OrderedDict()
_LAST_REQUEST = 0.0


def _public_json(url, cache_dir, *, timeout=15):
    """Fetch one bounded record, caching successes and short-lived failures."""
    global _LAST_REQUEST
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {"pubchem.ncbi.nlm.nih.gov", "rest.uniprot.org"}:
        raise ValueError("Use an approved PubChem or UniProt HTTPS endpoint.")
    path = Path(cache_dir) / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    # Serialize cache misses so concurrent requests cannot duplicate a download.
    with _REQUEST_LOCK:
        if path.is_file():
            try:
                if path.stat().st_size <= 1024 * 1024:
                    stored = json.loads(path.read_text(encoding="utf-8"))
                    if stored["url"] == url and isinstance(stored["record"], dict):
                        return stored["record"]
            except (OSError, ValueError, KeyError, TypeError):
                pass
        failure = _FAILURES.get(url)
        if failure and time.monotonic() < failure[0]:
            raise ValueError(failure[1])
        delay = 0.25 - (time.monotonic() - _LAST_REQUEST)
        if delay > 0:
            time.sleep(delay)
        try:
            _LAST_REQUEST = time.monotonic()
            with urlopen(Request(url, headers={"User-Agent": "DTI-Predictor/1.0"}), timeout=timeout) as response:
                final = urlparse(response.geturl())
                if final.scheme != "https" or final.hostname != parsed.hostname:
                    raise ValueError("The molecular provider redirected to an unsupported host.")
                content = response.read(1024 * 1024 + 1)
            if len(content) > 1024 * 1024:
                raise ValueError("Molecular metadata exceeds the 1 MB limit.")
            if parsed.path.endswith(".fasta"):
                lines = content.decode("utf-8").strip().splitlines()
                if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
                    raise ValueError("Expected exactly one UniProt FASTA record.")
                fields = lines[0].split("|")
                record = {"primaryAccession": fields[1] if len(fields) >= 3 else "",
                          "sequence": {"value": "".join(lines[1:])}}
            else:
                record = json.loads(content)
            if not isinstance(record, dict):
                raise ValueError("The molecular provider returned an invalid record.")
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
            code = getattr(error, "code", None)
            if code in {400, 404, 410}:
                message = f"No record found at {parsed.hostname}. Check the identifier or supply source data."
            elif isinstance(error, (URLError, TimeoutError)) or isinstance(error.__cause__, TimeoutError):
                message = f"{parsed.hostname} could not be reached (network or timeout). Retry shortly or use local data."
            elif "redirected" in str(error):
                message = (f"{parsed.hostname} redirected this request (often a temporary rate-limit/abuse block). "
                           "Wait a few minutes, or use the offline name index / local IDs.")
            else:
                message = f"{parsed.hostname} is unavailable or returned invalid data. Use local source data or retry shortly."
            _FAILURES[url] = (time.monotonic() + (300 if code in {400, 404, 410} else 30), message)
            _FAILURES.move_to_end(url)
            while len(_FAILURES) > 128:
                _FAILURES.popitem(last=False)
            raise ValueError(message) from error
        _FAILURES.pop(url, None)
        _atomic_structure_cache(path, json.dumps({"url": url, "record": record}))
        return record


def protein_accession(value):
    """Validate a UniProt accession without accepting free-text names."""
    identity = str(value or "").strip().upper()
    if not re.fullmatch(r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-[1-9][0-9]*)?", identity):
        raise ValueError("Enter a UniProt accession such as P00918 or P00533, or load a PDB manually.")
    return identity


def search_proteins(name, *, cache_dir, organism=""):
    """Return bounded UniProt candidates; callers must let the user choose an entry."""
    def phrase(value, label, required=False):
        text = str(value or "").strip()
        if (required and not text) or len(text) > 160 or any(ord(c) < 32 for c in text):
            raise ValueError(f"Enter a {label} of 1–160 characters.")
        return text.replace("\\", "\\\\").replace('"', '\\"')

    term = phrase(name, "protein or gene name", required=True)
    species = phrase(organism, "species name")
    try:
        accession = protein_accession(name)
    except ValueError:
        accession = ""
    if accession:
        # An accession names exactly one entry; a name/gene search for it returns
        # nothing, so look the entry up directly and ignore the species filter.
        query = f"accession:{accession.split('-')[0]}"
    else:
        query = f'(protein_name:"{term}" OR gene:"{term}")'
        if species:
            query += f' AND organism_name:"{species}"'
    url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
        "query": query, "format": "json", "size": 20,
        "fields": "accession,protein_name,gene_names,organism_name,reviewed",
    })
    record = _public_json(url, cache_dir)
    rows = record.get("results")
    if not isinstance(rows, list):
        raise ValueError("UniProt returned invalid search results. Please retry.")
    # Reviewed Swiss-Prot entries first; the sort is stable within each group.
    return sorted(_uniprot_candidates(rows[:20]), key=lambda entry: not entry["reviewed"])


def _uniprot_candidates(rows):
    """Parse UniProt JSON rows into distinct, validated candidate entries."""
    candidates, seen = [], set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            accession = protein_accession(row.get("primaryAccession"))
            description = row.get("proteinDescription") or {}
            full_name = (description.get("recommendedName") or {}).get("fullName") or {}
            if not full_name:
                alternatives = description.get("submissionNames") or []
                full_name = alternatives[0].get("fullName", {}) if alternatives else {}
            protein_name = str(full_name.get("value") or accession)
            species_name = str((row.get("organism") or {}).get("scientificName") or "Unknown species")
            genes = ", ".join(str(gene["geneName"]["value"]) for gene in row.get("genes", [])
                              if isinstance(gene, dict) and isinstance(gene.get("geneName"), dict)
                              and gene["geneName"].get("value"))
        except (ValueError, TypeError, AttributeError, KeyError):
            continue
        if accession not in seen:
            seen.add(accession)
            candidates.append({"id": accession, "name": protein_name, "genes": genes,
                               "organism": species_name,
                               "reviewed": row.get("entryType") == "UniProtKB reviewed (Swiss-Prot)"})
    return candidates


def resolve_protein_sequence(identity, *, cache_dir):
    """Retrieve an exact UniProt sequence independently of the training graph."""
    identity = protein_accession(identity)
    extension = "fasta" if "-" in identity else "json"
    url = f"https://rest.uniprot.org/uniprotkb/{identity}.{extension}"
    record = _public_json(url, cache_dir)
    if record.get("primaryAccession") != identity:
        raise ValueError("UniProt redirected this accession; enter its current primary accession explicitly.")
    sequence_record = record.get("sequence")
    sequence = str(sequence_record.get("value", "")).upper() if isinstance(sequence_record, dict) else ""
    if not 10 <= len(sequence) <= 10000 or not set(sequence) <= set("ACDEFGHIKLMNPQRSTVWYXUO"):
        raise ValueError("The protein sequence is missing or exceeds the 10,000-residue preview limit.")
    return {"id": identity, "sequence": sequence, "source": "UniProt", "source_url": url}


def resolve_drug_smiles(identity, *, cache_dir):
    """Resolve one PubChem CID or unambiguous exact compound name."""
    text = str(identity or "").strip()
    if not text or len(text) > 160 or any(ord(character) < 32 for character in text):
        raise ValueError("Enter a PubChem CID, a compound name, or source SMILES.")
    if re.fullmatch(r"[1-9][0-9]*(?:\.0+)?", text):
        cid = text.split(".")[0]
    else:
        if re.fullmatch(r"[0-9.]+", text):
            raise ValueError("A PubChem CID must be a positive integer.")
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + quote(text, safe="") + "/cids/JSON?name_type=complete"
        record = _public_json(url, cache_dir)
        identifiers = record.get("IdentifierList")
        cids = identifiers.get("CID", []) if isinstance(identifiers, dict) else []
        if not isinstance(cids, list) or len(cids) != 1 or type(cids[0]) is not int or cids[0] < 1:
            raise ValueError("This compound name is missing or ambiguous. Enter an exact PubChem CID or SMILES.")
        cid = str(cids[0])
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/ConnectivitySMILES/JSON"
    record = _public_json(url, cache_dir)
    table = record.get("PropertyTable")
    rows = table.get("Properties", []) if isinstance(table, dict) else []
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict) or str(rows[0].get("CID")) != cid:
        raise ValueError("PubChem returned a mismatched compound identifier.")
    smiles = rows[0].get("ConnectivitySMILES") or rows[0].get("CanonicalSMILES")
    if not isinstance(smiles, str) or not smiles.strip() or len(smiles) > 10000:
        raise ValueError("PubChem has no usable SMILES for this compound. Supply source SMILES.")
    return {"id": cid, "smiles": smiles, "source": "PubChem", "source_url": url}


def _search_phrase(value, label, required=False):
    raw = str(value or "")
    text = " ".join(raw.split())
    if (required and not text) or len(text) > 160 or any(ord(c) < 32 and c not in " \t" for c in raw):
        raise ValueError(f"Enter a {label} of 1–160 characters.")
    return text


def _pubchem_properties(cids, cache_dir):
    """Return {cid: (title, smiles)} for at most 100 CIDs in one request."""
    cids = [str(int(cid)) for cid in cids][:100]
    if not cids:
        return {}
    url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/" + ",".join(cids)
           + "/property/Title,ConnectivitySMILES/JSON")
    table = _public_json(url, cache_dir).get("PropertyTable")
    rows = table.get("Properties", []) if isinstance(table, dict) else []
    found = {}
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and str(row.get("CID")) in cids:
            smiles = row.get("ConnectivitySMILES") or row.get("CanonicalSMILES") or ""
            found[str(row["CID"])] = (str(row.get("Title") or f"CID {row['CID']}"), str(smiles))
    return found


def search_drugs(name, *, cache_dir, limit=10):
    """Return PubChem candidates (exact name first); callers let the user choose."""
    text = _search_phrase(name, "drug name or PubChem CID", required=True)
    if re.fullmatch(r"[1-9][0-9]*(?:\.0+)?", text):
        cids = [text.split(".")[0]]
    else:
        cids = []
        for name_type in ("complete", "word"):
            url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/" + quote(text, safe="")
                   + f"/cids/JSON?name_type={name_type}")
            try:
                record = _public_json(url, cache_dir)
            except ValueError as error:
                if str(error).startswith("No record"):
                    continue
                raise
            identifiers = record.get("IdentifierList")
            for cid in identifiers.get("CID", []) if isinstance(identifiers, dict) else []:
                if type(cid) is int and cid > 0 and str(cid) not in cids:
                    cids.append(str(cid))
            if len(cids) >= limit:
                break
        cids = cids[:limit]
    properties = _pubchem_properties(cids, cache_dir)
    return [{"id": cid, "name": properties[cid][0], "smiles": properties[cid][1], "source": "PubChem"}
            for cid in cids if cid in properties]


# ---------------------------------------------------------------------------
# Offline name index for graph entities (built once while online).
# ---------------------------------------------------------------------------

def _normalize(text):
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def load_name_index(path):
    """Load {'drug': {id: {...}}, 'protein': {id: {...}}}; empty when unavailable."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"drug": {}, "protein": {}}
    if not isinstance(data, dict):
        return {"drug": {}, "protein": {}}
    return {entity: data.get(entity) if isinstance(data.get(entity), dict) else {}
            for entity in ("drug", "protein")}


def _looks_like_identifier(query, entity):
    """True when the query is a UniProt accession or a PubChem CID, not a name."""
    if entity == "protein":
        try:
            protein_accession(query)
        except ValueError:
            return False
        return True
    return bool(re.fullmatch(r"[1-9][0-9]*(?:\.0+)?", str(query or "").strip()))


def search_local_names(index, query, entity, *, organism="", limit=20):
    """Rank offline entries by exact, prefix, word, substring and fuzzy matches."""
    from difflib import SequenceMatcher

    needle = _normalize(query)
    species = _normalize(organism)
    if not needle:
        return []
    # An identifier names one entry, so near-miss accessions or CIDs are noise,
    # not suggestions: rank them by exact and prefix matches only.
    exact_only = _looks_like_identifier(query, entity)
    ranked = []
    for identity, entry in (index.get(entity) or {}).items():
        if not isinstance(entry, dict):
            continue
        if species and species not in _normalize(entry.get("organism", "")):
            continue
        names = [entry.get("name", ""), identity, *str(entry.get("genes", "")).split(","),
                 *(entry.get("synonyms") or [])]
        best = 0.0
        for candidate in map(_normalize, names):
            if not candidate:
                continue
            if candidate == needle:
                best = max(best, 4.0)
            elif candidate.startswith(needle):
                best = max(best, 3.0)
            elif f" {needle} " in f" {candidate} ":
                best = max(best, 2.5)
            elif needle in candidate:
                best = max(best, 2.0)
            elif not exact_only and len(needle) >= 4 and abs(len(candidate) - len(needle)) <= 3:
                ratio = SequenceMatcher(None, needle, candidate).ratio()
                if ratio >= 0.8:
                    best = max(best, ratio)
        if best:
            ranked.append((-best, len(str(entry.get("name", ""))), identity, entry))
    ranked.sort(key=lambda item: item[:3])
    return [dict(entry, id=identity, source="Offline index") for _, _, identity, entry in ranked[:limit]]


def build_name_index(mappings, out_path, *, cache_dir, progress=print, give_up_after=3):
    """Fetch PubChem titles and UniProt names for every mapped graph entity.

    Requests are batched (100 CIDs, 50 accessions) and cached, so an interrupted
    build resumes cheaply. A provider that fails `give_up_after` batches in a row
    is abandoned for this run: hammering a rate-limited endpoint only extends the
    block, and the next run resumes from whatever was already stored.
    """
    if not isinstance(give_up_after, int) or give_up_after < 1:
        raise ValueError("give_up_after must be a positive integer.")
    index = load_name_index(out_path)
    cids = sorted({str(int(float(key))) for key in mappings.get("drug", {})
                   if re.fullmatch(r"[1-9][0-9]*(?:\.0+)?", str(key))} - set(index["drug"]), key=int)
    consecutive = 0
    for start in range(0, len(cids), 100):
        batch = cids[start:start + 100]
        try:
            for cid, (title, _) in _pubchem_properties(batch, cache_dir).items():
                index["drug"][cid] = {"name": title}
            consecutive = 0
        except ValueError as error:
            consecutive += 1
            progress(f"drugs {start}-{start + len(batch)}: {error}")
            if consecutive >= give_up_after:
                progress(f"Stopping the PubChem phase after {consecutive} failed batches in a row; "
                         f"{len(index['drug'])}/{len(cids)} drug names stored. Rerun later to resume.")
                break
        progress(f"drugs {min(start + 100, len(cids))}/{len(cids)}")
    proteins = mappings.get("protein") or mappings.get("target") or {}
    accessions = []
    for key in proteins:
        try:
            accessions.append(protein_accession(key))
        except ValueError:
            continue
    accessions = sorted(set(accessions) - set(index["protein"]))
    consecutive = 0
    for start in range(0, len(accessions), 50):
        batch = accessions[start:start + 50]
        url = "https://rest.uniprot.org/uniprotkb/search?" + urlencode({
            "query": " OR ".join(f"accession:{accession}" for accession in batch),
            "format": "json", "size": 500,
            "fields": "accession,protein_name,gene_names,organism_name",
        })
        try:
            rows = _public_json(url, cache_dir, timeout=30).get("results") or []
        except ValueError as error:
            consecutive += 1
            progress(f"proteins {start}-{start + len(batch)}: {error}")
            if consecutive >= give_up_after:
                progress(f"Stopping the UniProt phase after {consecutive} failed batches in a row; "
                         f"{len(index['protein'])}/{len(accessions)} protein names stored. Rerun later to resume.")
                break
            continue
        consecutive = 0
        for entry in _uniprot_candidates(rows):
            if entry["id"] in batch:
                index["protein"][entry["id"]] = {key: entry[key] for key in ("name", "genes", "organism")}
        progress(f"proteins {min(start + 50, len(accessions))}/{len(accessions)}")
    _atomic_structure_cache(Path(out_path), json.dumps(index, ensure_ascii=False, indent=1))
    return index


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Build the offline drug/protein name index used by the app.")
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--mappings", default=root / "data/processed/entity_mappings.json")
    parser.add_argument("--out", default=root / "data/processed/entity_names.json")
    parser.add_argument("--cache", default=root / "data/raw/molecular_metadata")
    args = parser.parse_args()
    with open(args.mappings, encoding="utf-8") as stream:
        result = build_name_index(json.load(stream), args.out, cache_dir=args.cache)
    print(f"Wrote {len(result['drug'])} drug and {len(result['protein'])} protein names to {args.out}",
          file=sys.stderr)
