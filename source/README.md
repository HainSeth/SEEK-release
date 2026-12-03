# SEEK historical scientific source, v0.0.0

This source accompanies the seven historical checkpoint bundles. The selected handoff contains Synthea CSV ingestion, terminology alignment algorithms, MEDS conversion, train-split tokenizer fitting, packed-stream preparation, model training, inference, benchmark construction, evaluation and scaling figures. `source-provenance.json` distinguishes the final project handoff, the packaging revision and each checkpoint's recorded producer. A null producer means the original revision is unknown. `source-files.json` lists the Git blob identity and treatment of every historical file used here.

## Starting points

From a writable study checkout with the scientific Python dependencies installed, run the following commands to inspect the stage-specific parameters. Use a separate working copy when running stages that create reports, generated datasets, checkpoints or caches.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python src/seek/ingestion/synthea_csv_to_parquet.py --help
python src/seek/meds/build_meds.py --help
python src/seek/tokenization/build_tokenized_dataset.py --help
python src/seek/training/foundation_model_training.py --help
python src/seek/evaluation/foundation_model_evaluation.py --help
python scripts/collect_scaling_results.py --help
python scripts/plot_scaling_results.py --help
```

Use the tokenizer and evaluated weights from the matching model bundle for historical inference. The benchmark and results components carry the curated evaluation inputs and outcomes. The release dataset exposes a projection of the historical MEDS data. The packaged MEDS-Extract event specification omits the two source terminology fields from its output. Its original Git blob is identified in the file inventory for authorized historical reconstruction. Use a licensed research checkout and its original source inputs for an upstream reconstruction.

## External inputs

The first included ingestion command accepts the simulator's CSV export. Recreating the same simulated patients also requires the original Synthea build, modules and settings, population parameters and seeds. Their identities have not been established from this source selection. The eFabric scientific environment was maintained separately in `eotles/ai-research-env`. The cluster launchers record bootstrap references. Exact training dependency lock and accelerator details must be recovered from the original runs for a bitwise reconstruction. Historical configuration filenames identify scientific protocols independently of the public release number.

For upstream alignment, provision the original locally licensed terminology resources (including SNOMED CT US, RxNorm and OHDSI Athena), project override CSVs and rule tables at the locations accepted by the alignment modules. Three modules load selected assignments from a separately provisioned directory. Set `SEEK_PRIVATE_ALIGNMENT_RULES` to the private root. Each file is UTF-8 text consisting of one Python literal at `<module>/<assignment>.txt`. In an authorized checkout, the source value can be recovered with the standard library's `ast.get_source_segment` on the value of the named top-level assignment at the handoff revision. Preserve the tuple, list, dictionary or set type. The required module and assignment names appear in `source-provenance.json`. Keep these files outside the release. Downstream model inference from the verified sample is independent of the alignment stage.

The source archive omits the manuscript submodule, repository history, fixtures, prepared vocabulary tables, raw/intermediate patient and terminology data, reusable simulator binaries and environment bootstraps. The historical eFabric launchers expect the research checkout, network access and separately provisioned services. Use the portable example for the tested consumer installation. Public rights for the selected text, code, target labels and benchmark definitions still require the release owner's review. See `docs/release/LICENSING.md` for the component terms.
