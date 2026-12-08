#!/usr/bin/env bash
# Download SEEK release components at their pinned revisions and verify them.
#
#   scripts/seek_get.sh <component> [<component> ...]     e.g. scripts/seek_get.sh SEEK-T sample-dataset
#
# Components are the keys of release/hosting.json (SEEK-T, SEEK-M, benchmark, ...). Each lands in
# downloads/<component> and is checked against its manifest digest with the release's own verifier.
# Run with the project's Python environment active; `hf` comes from huggingface_hub. See docs/agents.md.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ $# -gt 0 ]] || { sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
command -v hf >/dev/null || { echo "seek_get: 'hf' not found. Activate the environment from docs/agents.md (it installs huggingface_hub)." >&2; exit 1; }

for component in "$@"; do
  pin=$(python - "$component" <<'PY'
import json, sys
pins = json.load(open("release/hosting.json"))["hub_pins"]
name = sys.argv[1]
if name not in pins:
    sys.exit(f"seek_get: unknown component {name!r}. Choose from: {', '.join(pins)}")
p = pins[name]
print(p["repo_id"], p["repo_type"], p["revision"], p["manifest_sha256"])
PY
  )
  read -r repo type rev sha <<< "$pin"
  hf download "$repo" --repo-type "$type" --revision "$rev" \
    --local-dir "downloads/$component" --exclude .gitattributes --quiet >/dev/null
  python -B consumer-source/scripts/release_assets.py verify --hub-download \
    --bundle "downloads/$component" --manifest-sha256 "$sha" >/dev/null
  echo "downloads/$component verified at $rev"
done
