# The SEEK project page

The homepage and interactive tutorial are static files in `docs/`. To preview a checkout, run this command from the repository root and open <http://localhost:8000/>.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

## Publish on GitHub Pages

The [public SEEK site](https://eotles.com/SEEK-release/) serves the root of `gh-pages`. Edit the site in `docs/` on a feature branch. After those changes reach `main`, publish the merged directory from a checkout with push access.

```sh
git fetch origin refs/heads/main:refs/remotes/origin/main refs/heads/gh-pages:refs/remotes/origin/gh-pages
pages_commit=$(git commit-tree 'origin/main:docs' -p origin/gh-pages -m 'Publish the SEEK project website')
git push origin "$pages_commit:refs/heads/gh-pages"
```

This publishes the exact files in `main:docs`, including `.nojekyll`. The **pages build and deployment** run in GitHub Actions reports when the update is live. For a new fork, you can instead select **Deploy from a branch**, **main**, and **/docs** in **Settings → Pages**.

After deployment, open the project URL and navigate to the tutorial. Check that the sample loads, the record and continuation appear separately, and live generation works after requesting the model. Verify both pages at the project path, including a direct reload of `tutorial.html`.

## Reproduce the tutorial

The lab uses the original FP32 SEEK-T checkpoint and the matching 32-patient training sample pinned in the [release quickstart](../README.md#run-seek-t-on-a-synthetic-patient). Three short histories illustrate an emergency visit, a wellness visit and an ambulatory visit. [Three visits over time](tutorial.html?case=three-visits#trajectory-map) follows the same ambulatory patient from the first visit for bronchitis through a wellness visit and a later visit for a sore throat. The two excerpts end at tokens 15 and 30 of row 29 in `examples/train/0.parquet`. Each of the four starting histories has three recorded continuations sampled with Transformers on CPU at temperature 0.8, using seeds 42, 43 and 44. The observed continuation comes from the same patient's record after that history ends.

After following the quickstart setup and download commands, regenerate the case data and check the browser decoder from the repository root.

```sh
python scripts/pages/build_tutorial.py --model downloads/SEEK-T --sample downloads/sample
node scripts/pages/check_tutorial.mjs downloads/SEEK-T/checkpoint/model.safetensors
```

The browser fetches the pinned 26.4 MB checkpoint from Hugging Face only when a visitor starts live generation. A Web Worker checks the SHA-256 digest and runs inference locally. It keeps the weights in memory for subsequent runs in the tab. The bundled replays and first-token probabilities work independently of that download.

The comparison lab samples up to 32 new tokens per run. Each case retains its browser-generated paths when the visitor switches cases or reloads in the same tab. The map has a visibility control for each path. Expand **Model input and output** below the map for the decoded sequences and probabilities. Its first-token probabilities describe the next draw at the displayed sampling temperature. The full release supports an 8,192-token context.

## Clinical labels and the trajectory map

The map opens in **Branching paths** on a first visit and remembers an explicit layout choice on the same browser. The wellness comparison link opens in **Embedding height (PCA)**, which plots the position of each token in the sequence against its score on the first principal component (PC1) of SEEK-T’s input embeddings. The build normalizes each embedding to unit length and fits the projection on all 1,207 vocabulary rows, checking their IDs against the release. All histories and continuations use the same scale. PC1 explains 16.45% of the variance. Identical IDs occupy the same height, and different IDs can project to similar heights. The inspector reports the full 256-dimensional cosine similarity between tokens at the same sequence position. These are input-token representations. They do not incorporate the preceding patient history.

In **Compare futures**, select two paths to jump to their first matching token after the split or their highest-cosine pair of different tokens at aligned positions. In **Branching paths**, paths separate at their first different token. A ring represents a decoded event group, which can span several raw tokens. Choosing a group selects its first visible token. Moving by individual token updates the group and the same-position comparison for every displayed path. Both layouts also support live runs and the observed continuation from the simulated record.

The **Token dictionary** uses the released vocabulary, fitted measurement boundaries, and the cohort’s index of clinical codes. It supports lookup in both directions, links each observed clinical code to its token pieces, and shows ranges for each fitted test and unit. Bare result bins and shared code fragments need neighboring tokens for clinical interpretation.

Rebuild the site assets with the quickstart Python dependencies. The export scripts verify the input manifests and check the fitted token IDs against the tutorial vocabulary.

```sh
hf download eotles/SEEK-dataset --repo-type dataset \
  --revision e70707c4d36dce21dd1c780c650ff627972010de \
  --include 'tokenizer/*' metadata/codes.parquet seek-release-manifest.json --local-dir downloads/fitted
python scripts/pages/build_token_lookup.py --dataset downloads/fitted
python scripts/pages/build_token_atlas.py --model downloads/SEEK-T
```

The projection and normalized float32 vectors are static assets. The browser verifies the vector file’s SHA-256 digest before computing cosine similarities.

Display names are local, so browsing a history does not send its codes to a terminology service. [Clinical terminology](lab/terminology.html) identifies the sources for diagnoses, medications, procedures, reasons for visits and measurements. [Diagnosis and medication sources](lab/clinical-code-sources.md) includes the dictionary rebuild commands. Complete codes and isolated fragments have separate display rules.

## Reuse and attribution

Page text and SEEK-authored synthetic data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `docs/lab/cases.json` contains excerpts of the v0.0.0 synthetic sample, the model vocabulary, and recorded outputs. It identifies the source revisions and the transformation. The code, weights and tokenizer use the [release software license](../LICENSE). The Instrument Sans and Spectral fonts retain their notices in `docs/assets/fonts/`.

## Forecast experiments

`experiments.html#population` combines post-discharge visit counts from 32 held-out synthetic patients. Each contributes one independent draw from their own trajectories with sufficient follow-up. Discrete convolution produces the distribution of cohort totals and the chance of exceeding a visitor-selected workload threshold. The chart opens with the probability distribution of total encounters. Visitors can walk through one possible cohort total and enable capacity planning to set a threshold. The observed comparison uses the same patients and window. Windows align to each discharge.

`experiments.html#patient` uses the **same 32 SEEK-T draws per patient** across five event definitions. A draw has a known binary outcome if the event has already occurred, if follow-up covers the window, or if death precludes further events. The display identifies unresolved draws and shows how the estimate would change if every unresolved draw had the outcome or none did. The benchmark table further down the page reports a separate published evaluation on full held-out panels.

To regenerate the static experiment data, use the CPU quickstart dependencies and the pinned SEEK-T model download described above. Run the following commands from this repository. The scripts verify input digests.

```sh
hf download eotles/SEEK-benchmark --repo-type dataset --revision c35602bae8b157ebc80a72067b80d502ff0927be \
  --include 'panels/shared_future/ed_discharge/*.parquet' --local-dir downloads/SEEK-benchmark
hf download eotles/SEEK-dataset --repo-type dataset --revision e70707c4d36dce21dd1c780c650ff627972010de \
  --include 'data/held_out/0.parquet' --local-dir downloads/SEEK-dataset
python scripts/pages/build_forecast_experiments.py --model downloads/SEEK-T \
  --benchmark downloads/SEEK-benchmark --dataset downloads/SEEK-dataset
hf download eotles/SEEK-figure-results --repo-type dataset --revision f15a003f47eba1876dea7c1d9d8aa6e159541eae \
  --include 'figure-09-paired-comparisons.csv' --local-dir downloads/SEEK-figure-results
python scripts/pages/build_forecast_benchmarks.py downloads/SEEK-figure-results/figure-09-paired-comparisons.csv
node scripts/pages/check_forecast_experiments.mjs
node scripts/pages/check_forecast_tokens.mjs --strict
node scripts/pages/check_local_forecast.mjs downloads/SEEK-T/checkpoint/model.safetensors
```

The private preview includes all 32 sets of precomputed token traces. The GitHub checkout includes 31. For Patient 04, the checkout opens with the original outcome estimates. Visitors can sample a fresh set of 32 futures on their device or open a locally regenerated trace file. Running the Python build above recreates every original trace from the public release. Run the token check without `--strict` to check only the shipped files.

Fresh sampling reads the prefix from the pinned public benchmark, verifies the checkpoint, and samples locally with a new seed. The chart and outcome estimates switch to those same new draws. The optional Parquet reader and its license notices can be rebuilt with `bash scripts/pages/build_forecast_reader.sh`.

The token heat map shows one sampled path per row. Columns count generated tokens from discharge. Colors identify the clinical outcomes at their original token positions. Changing the follow-up window changes which events count.

The forecast data file records patient selection, model input lengths, source revisions and hashes, independent random seeds, event definitions, and follow-up per draw. Benchmark and MEDS excerpts are adapted from the v0.0.0 release by Erkin Ötleş and the SEEK contributors under CC BY 4.0.

## Interactive guides

The [pipeline walkthrough](pipeline.html) follows six stages from Synthea records to held-out evaluation. Its central diagram follows the record through each stage. The stage narrative and accompanying figures alternate sides on wide screens. Small screens use a compact stage index, and visitors who prefer reduced motion can follow the static flow. Sections link to the release inputs, code and outputs, with a complete resource map at the end.

In the [generation guide](generation.html), the visitor can choose or sample one of three tokens, append it, and revisit a choice. Each branch uses the released checkpoint’s full-vocabulary probabilities for that exact prefix. The guided draw samples among the three displayed alternatives at temperature 0.8. The first five choices are precomputed so a visitor can start immediately. Continuing loads the pinned SEEK-T weights and scores the actual prefix after every choice. Visitors can also open a downloaded copy of the same checkpoint. Each fork retains its other candidates. The checkpoint has an 8,192-token context window, including the starting history.

[Inside SEEK-T](model.html) displays attention weights, contextual representations and next-token predictions captured from the released checkpoint for the three tutorial prefixes. All three guides run from static assets. To regenerate the two model-based guides after following the CPU quickstart, run these commands from the repository root.

```sh
python scripts/pages/build_generation_paths.py --model downloads/SEEK-T --sample downloads/sample
python scripts/pages/build_model_inspector.py --model downloads/SEEK-T
node scripts/pages/check_generation.mjs downloads/SEEK-T/checkpoint/model.safetensors
```

The forecast patient descriptions use observed history through the index ED discharge. Rebuild the profiles with the pinned benchmark and MEDS downloads used for the forecast experiments.

```sh
python scripts/pages/build_patient_profiles.py --benchmark downloads/SEEK-benchmark --dataset downloads/SEEK-dataset
```
