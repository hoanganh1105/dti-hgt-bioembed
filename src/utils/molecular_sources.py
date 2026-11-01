"""Resolve public molecular identifiers with bounded, cached requests."""

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from utils.xai import _atomic_structure_cache

_REQUEST_LOCK = threading.Lock()
_FAILURES = OrderedDict()
_LAST_REQUEST = 0.0


def _public_json(url, cache_dir):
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
            with urlopen(Request(url, headers={"User-Agent": "DTI-Predictor/1.0"}), timeout=8) as response:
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
            message = (f"No record found at {parsed.hostname}. Check the identifier or supply source data."
                       if code in {400, 404, 410} else
                       f"{parsed.hostname} is unavailable or returned invalid data. Use local source data or retry shortly.")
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
