#!/usr/bin/env bash
# Download SEEK release components at their pinned revisions and verify them.
#
#   scripts/seek_get.sh <component> [<component> ...]     e.g. scripts/seek_get.sh SEEK-T sample-dataset
#
# Components are the keys of release/hosting.json (SEEK-T, SEEK-M, benchmark, ...). Each lands in
# downloads/<component> and is checked against its manifest digest with the release's own verifier.
# A component that is already there and passes that check is not downloaded again.
# Run with the project's Python environment active; `hf` comes from huggingface_hub. See docs/agents.md.
set -euo pipefail
[[ $# -gt 0 ]] || { sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v hf >/dev/null || { echo "seek_get: 'hf' not found. Activate the environment from docs/agents.md (it installs huggingface_hub)." >&2; exit 1; }

# Resolve every name first, so a mistyped one stops the run before anything downloads.
pins=$(python - "$@" <<'PY'
import json, sys
pins = json.load(open("release/hosting.json"))["hub_pins"]
sizes = json.load(open("release/distribution.lock.json"))["components"]
unknown = [name for name in sys.argv[1:] if name not in pins]
if unknown:
    sys.exit(f"seek_get: unknown component {', '.join(map(repr, unknown))}. Choose from: {', '.join(pins)}")
for name in sys.argv[1:]:
    p, size = pins[name], sizes.get(name, {}).get("bytes")
    size = "size not recorded" if size is None else f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.{0 if size >= 1e6 else 1}f} MB"
    print(name, p["repo_id"], p["repo_type"], p["revision"], p["manifest_sha256"], size)
PY
)

verify() {
  python -B consumer-source/scripts/release_assets.py verify --hub-download \
    --bundle "downloads/$1" --manifest-sha256 "$2" >/dev/null
}

while read -r component repo type rev sha size <&3; do
  if ! verify "$component" "$sha" 2>/dev/null; then
    echo "downloads/$component: downloading $size from $repo ..."
    hf download "$repo" --repo-type "$type" --revision "$rev" \
      --local-dir "downloads/$component" --exclude .gitattributes --quiet >/dev/null \
      || { echo "seek_get: download of $component failed. Rerun the same command; components that already verified are skipped." >&2; exit 1; }
    verify "$component" "$sha"
  fi
  echo "downloads/$component verified at $rev"
done 3<<< "$pins"
