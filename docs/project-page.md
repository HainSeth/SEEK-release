# The SEEK project page

The homepage and interactive tutorial are static files in `docs/`. To preview a checkout, run this command from the repository root and open <http://localhost:8000/>.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

## Publish on GitHub Pages

In the repository’s **Settings → Pages**, select **Deploy from a branch**, choose `main` and `/docs`, then save. GitHub publishes changes to `docs/` after they reach `main`. The existing `.nojekyll` file keeps the tutorial assets in their original form. If you maintain a fork, use the project URL shown in its Pages settings.

After deployment, open the project URL and navigate to the tutorial. Check that the sample loads, the record and continuation appear separately, and live generation works after requesting the model. Verify both pages at the project path, including a direct reload of `tutorial.html`.

## Reproduce the tutorial

The lab uses the original FP32 SEEK-T checkpoint and the matching 32-patient training sample pinned in the [release quickstart](../README.md#run-seek-t-on-a-synthetic-patient). Three short prefixes illustrate an emergency visit, a wellness visit and an ambulatory visit. Each has three recorded continuations sampled with Transformers on CPU at temperature 0.8, using seeds 42, 43 and 44. The observed continuation comes from the corresponding synthetic record.

After following the quickstart setup and download commands, regenerate the case data and check the browser decoder from the repository root.

```sh
python scripts/pages/build_tutorial.py --model downloads/SEEK-T --sample downloads/sample
node scripts/pages/check_tutorial.mjs downloads/SEEK-T/checkpoint/model.safetensors
```

The browser fetches the pinned 26.4 MB checkpoint from Hugging Face only when a visitor starts live generation. A Web Worker checks the SHA-256 digest and runs inference locally. It keeps the weights in memory for subsequent runs in the tab. The bundled replays and first-token probabilities work independently of that download.

The interactive lab limits each continuation to 32 new tokens. Its first-token probabilities describe the next draw at the displayed sampling temperature. The full release supports an 8,192-token context.

## Clinical labels and the trajectory map

The map gives paths a common segment for every matching prefix. A ring represents a decoded event, which can span multiple tokens. Visitors can inspect the same event by selecting its ring or stepping through the event menu. Enabling the observed continuation shows the rest of the original simulated record.

Display names are local, so browsing a history does not send its codes to a terminology service. [Clinical terminology](lab/terminology.html) identifies the sources for diagnoses, medications, procedures, reasons for visits and measurements. [Diagnosis and medication sources](lab/clinical-code-sources.md) includes the dictionary rebuild commands. Complete codes and isolated fragments have separate display rules.

## Reuse and attribution

Page text and SEEK-authored synthetic data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `docs/lab/cases.json` contains excerpts of the v0.0.0 synthetic sample, the model vocabulary, and recorded outputs. It identifies the source revisions and the transformation. The code, weights and tokenizer use the [release software license](../LICENSE). The Instrument Sans and Spectral fonts retain their notices in `docs/assets/fonts/`.
