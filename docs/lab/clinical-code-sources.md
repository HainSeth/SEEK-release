# Diagnosis and medication names in the tutorial

The display dictionaries identify complete codes assembled from adjacent SEEK v0.0.0 tokens. They use the same identifiers that appear in the exported patient records. Adding a name changes the display only.

## Diagnoses

The 2,700 diagnosis names are the full descriptions in the US CDC/NCHS FY 2026 ICD-10-CM code description file effective October 1, 2025. Another 1,854 entries identify category headings. The generator preserves the order file's valid-code indicator and partitions the two sets. Only codes whose components exist in the released tokenizer are included. These are display names at a documented terminology vintage. They do not date the recorded event or establish billability at its original encounter date.

The American Hospital Association identifies the US clinical modification as public domain. CDC attributes maintenance of ICD-10-CM to NCHS under authorization from WHO. WHO owns the underlying international ICD-10 classification. The source here is the US clinical modification. [CDC/NCHS description archive](https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2026/icd10cm-Code%20Descriptions-2026.zip) · [CDC ICD-10-CM overview](https://www.cdc.gov/nchs/icd/icd-10-cm/) · [AHA ICD-10-CM Coding Handbook, chapter 1](https://sponsors.aha.org/rs/710-ZLL-651/images/2022CodingHandbook_TOCandChap1.pdf)

## Medications

The medication snapshot contains 1,810 full, seven-character ATC codes and English substance names. The source is Wikidata structured data, retrieved December 4, 2026 under CC0. Each row keeps its Wikidata item ID and English label. The generator selects codes expressible by the released tokenizer. For each retained code, it checks the English label against the corresponding ATC substance name in ChEMBL 37 (released May 1, 2026). It accepts one matching item or an explicitly reviewed synonym for one of the three recorded tutorial drugs. Substances with ambiguous or unverified identities are omitted.

The three curated display names use familiar clinical synonyms for Wikidata items [paracetamol](https://www.wikidata.org/wiki/Q57055), [racemic warfarin](https://www.wikidata.org/wiki/Q113368879), and [penicillin V](https://www.wikidata.org/wiki/Q422215). The names describe an ingredient. The code alone does not give its dose, formulation, route or administration status.

ChEMBL's ATC service supplies the independent name check. The checked-in table carries Wikidata substance names and the reviewed display aliases. The WHO Collaborating Centre for Drug Statistics Methodology maintains the ATC classification. [Wikidata structured-data terms](https://www.wikidata.org/wiki/Wikidata:Copyright) · [Wikidata ATC property](https://www.wikidata.org/wiki/Property:P267) · [ChEMBL ATC service](https://www.ebi.ac.uk/chembl/api/data/atc_class.json?limit=1) · [WHO Collaborating Centre ATC index](https://atcddd.fhi.no/atc_ddd_index/)

## Reproduce the dictionaries

From the repository root, run:

```sh
python scripts/pages/build_clinical_codes.py
```

The script verifies the SHA-256 of the CDC archive and reads the checked-in, reviewed Wikidata snapshot. Pass `--icd-archive PATH` to use a local copy of the archive. To prepare an updated medication snapshot for review, pass `--refresh-medications`. This queries current public sources and reports the ChEMBL release. [Generator](https://github.com/eotles/SEEK-release/blob/main/scripts/pages/build_clinical_codes.py) · [Medication source rows](https://github.com/eotles/SEEK-release/blob/main/scripts/pages/data/medication-names.tsv)
