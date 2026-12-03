# SEEK terminology and external resource links

This page retains the external source and access links used during SEEK data-alignment and reproducibility work. It is intended to complement the executable alignment code and versioned provenance artifacts, not replace them. Where a terminology release is licensed or access-controlled, SEEK records the source/release identity but does not redistribute the underlying terminology files.

## Synthea

- Upstream repository: https://github.com/synthetichealth/synthea
- Basic setup and running: https://github.com/synthetichealth/synthea/wiki/Basic-Setup-and-Running
- CSV file data dictionary: https://github.com/synthetichealth/synthea/wiki/CSV-File-Data-Dictionary

## SNOMED CT and SNOMED CT to ICD-10-CM

- NLM SNOMED CT US Edition landing page: https://www.nlm.nih.gov/healthit/snomedct/index.html
- NLM SNOMED CT International Edition information: https://www.nlm.nih.gov/healthit/snomedct/international.html
- NLM SNOMED CT to ICD-10-CM mapping project: https://www.nlm.nih.gov/research/umls/mapping_projects/snomedct_to_icd10cm.html

The development environment used a local SNOMED CT US Edition release rather than a network API. The release path retained from the development notes was:

`SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20260301T120000Z.zip`

The corresponding NLM download target is access-controlled through UTS:

https://download.nlm.nih.gov/mlb/utsauth/USExt/SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20260301T120000Z.zip

The long UTS login redirect captured during development contained browser/session tracking parameters. The stable release target and the canonical UTS access pages are retained here instead.

## UMLS Terminology Services (UTS)

- UTS landing page: https://uts.nlm.nih.gov/uts/
- UMLS home: https://uts.nlm.nih.gov/uts/umls/home
- Sign up: https://uts.nlm.nih.gov/uts/signUp
- Profile: https://uts.nlm.nih.gov/uts/profile

These pages are the canonical entry points for obtaining the NLM terminology access required by portions of the SEEK alignment workflow.

## OHDSI Athena

- Athena vocabulary search/download interface: https://athena.ohdsi.org/search-terms/start

SEEK uses local terminology resources and version-controlled reviewed decisions for alignment. Athena is retained as a source/reference interface used during terminology work, including procedure and vocabulary relationship review.

## Reproducibility policy

For every external terminology dependency used in a scientific build, the final release documentation should record the terminology name, release/version or dated package when available, acquisition source, relevant license/access requirement, and the SEEK artifact or manifest that records its use. Stable landing pages are preferred over browser-specific URLs containing analytics or session parameters.
