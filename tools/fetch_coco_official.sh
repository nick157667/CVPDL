#!/usr/bin/env bash
# Download official COCO JPEGs listed in urls.txt (relative paths) into the cwd.
# Usage (inside data_official/): ../tools/fetch_coco_official.sh urls.txt [parallel]
fetch() {
  rel="$1"; [ -s "$rel" ] && return 0
  mkdir -p "$(dirname "$rel")"
  curl -s --retry 5 --retry-delay 2 --max-time 120 -o "$rel.part" "http://images.cocodataset.org/$rel" && mv "$rel.part" "$rel"
}
export -f fetch
cat "$1" | xargs -P "${2:-48}" -I{} bash -c 'fetch "$@"' _ {}
