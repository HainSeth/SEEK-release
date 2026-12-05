"""Generate the Pages diagnosis and drug dictionaries from public terminology.

Run python scripts/pages/build_clinical_codes.py to reproduce the checked-in module.
Use --refresh-medications to review newer Wikidata and ChEMBL records. The default
uses the versioned, validated medication snapshot in scripts/pages/data instead.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "scripts/pages/data/medication-names.tsv"
ICD_URL = "https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2026/icd10cm-Code%20Descriptions-2026.zip"
ICD_SHA = "a852eb91b3344ae38476e63816976ee1eeb94dcced7151118324f060e8499f88"
WIKIDATA_QUERY = 'SELECT ?code ?item ?name WHERE { ?item wdt:P267 ?code; rdfs:label ?name. FILTER(LANG(?name)="en") }'
EBI = "https://www.ebi.ac.uk"
# Public synonyms for the three bundled drug examples. Check exact source item
# identity and the independent substance name before using any display alias.
EXAMPLES = {
    "N02BE01": ("Q57055", "paracetamol", "paracetamol", "Acetaminophen (paracetamol)"),
    "B01AA03": ("Q113368879", "rac-warfarin", "warfarin", "Warfarin"),
    "J01CE02": ("Q422215", "penicillin v", "phenoxymethylpenicillin", "Penicillin V (phenoxymethylpenicillin)"),
}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "SEEK tutorial documentation (https://github.com/eotles/SEEK-release)"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def representable(code, system, vocabulary):
    return all(f"{system}//{part}//{value}" in vocabulary
               for part, value in [("1-3", code[:3]), ("4-5", code[3:5]), ("6-7", code[5:])] if value)


def diagnosis_tables(archive, vocabulary):
    if hashlib.sha256(archive).hexdigest() != ICD_SHA:
        raise ValueError("Expected the CDC FY2026 October 2025 ICD-10-CM code description archive.")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        lines = z.read("icd10cm-order-2026.txt").decode("utf-8").splitlines()
    diagnoses, headings = {}, {}
    for line in lines:
        # Fixed-width layout specified in icd10OrderFiles.pdf in the same ZIP.
        code, billable, name = line[6:13].strip(), line[14], line[77:].strip()
        if not representable(code, "ICD10CM", vocabulary):
            continue
        if billable not in ("0", "1") or not name:
            raise ValueError(f"Unexpected ICD-10-CM order row for {code}")
        destination = diagnoses if billable == "1" else headings
        destination[code] = name
    return diagnoses, headings


def collect_medications(wikidata_rows, atc_rows, vocabulary):
    # Wikidata's characteristic P267 can describe a product, variant or therapy;
    # an identifier alone does not establish an exact substance label.
    official = {r["level5"]: r["who_name"] for r in atc_rows}
    candidates = defaultdict(set)
    for row in wikidata_rows:
        code, name = row["code"]["value"], row["name"]["value"]
        item = row["item"]["value"].rsplit("/", 1)[-1]
        if re.fullmatch(r"[A-Z][0-9]{2}[A-Z]{2}[0-9]{2}", code) and representable(code, "ATC", vocabulary):
            candidates[code].add((item, name))
    checked = []
    for code, rows in sorted(candidates.items()):
        if code in EXAMPLES:
            item, wiki_name, reference_name, display = EXAMPLES[code]
            if (item, wiki_name) not in rows or official.get(code) != reference_name:
                raise ValueError(f"Review substance identity for {code}")
            checked.append((code, item, wiki_name, display))
        else:
            matches = [(item, name) for item, name in rows if official.get(code)
                       and name.casefold() == official[code].casefold()]
            if len(matches) == 1:
                item, name = matches[0]
                checked.append((code, item, name, name[:1].upper() + name[1:]))
    if not EXAMPLES.keys() <= {r[0] for r in checked}:
        raise ValueError("Missing medication in the recorded tutorial")
    return checked


def refresh_medications(vocabulary):
    query_url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": WIKIDATA_QUERY, "format": "json"})
    wikidata = json.loads(fetch(query_url))["results"]["bindings"]
    version = json.loads(fetch(EBI + "/chembl/api/data/status.json"))["chembl_db_version"]
    atc_rows = []
    path = "/chembl/api/data/atc_class.json?limit=1000"
    while path:
        data = json.loads(fetch(EBI + path))
        atc_rows.extend(data["atc"])
        path = data["page_meta"]["next"]
    rows = collect_medications(wikidata, atc_rows, vocabulary)
    with SNAPSHOT.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(("code", "wikidata_item", "english_label", "display_name"))
        writer.writerows(rows)
    print(f"Updated {len(rows)} Wikidata labels, verified against {version}. Update provenance when accepting changes.")


def write_module(path, tables):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write("// Generated by scripts/pages/build_clinical_codes.py. See clinical-code-sources.md.\n")
        for name, pairs in tables.items():
            out.write(f"export const {name} = ")
            out.write(json.dumps(pairs, ensure_ascii=False, indent=2, sort_keys=True))
            out.write(";\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icd-archive", type=Path, help="Use an already downloaded copy of the pinned CDC ZIP.")
    parser.add_argument("--refresh-medications", action="store_true")
    args = parser.parse_args()
    tutorial = json.loads((ROOT / "docs/lab/cases.json").read_text())
    vocabulary = {r["token"] for r in tutorial["vocabulary"]}
    diagnoses, headings = diagnosis_tables(args.icd_archive.read_bytes() if args.icd_archive else fetch(ICD_URL), vocabulary)
    if args.refresh_medications:
        refresh_medications(vocabulary)
    with SNAPSHOT.open(encoding="utf-8", newline="") as src:
        drugs = {r["code"]: r["display_name"] for r in csv.DictReader(src, delimiter="\t")}
    write_module(ROOT / "docs/lab/clinical-codes.js", {"diagnosisNames": diagnoses,
                                                       "diagnosisGroupNames": headings, "medicationNames": drugs})
    print(f"{len(diagnoses)} diagnoses, {len(headings)} category headings, {len(drugs)} medications.")


if __name__ == "__main__":
    main()
