#!/usr/bin/env bash
# Decides which jobs of ci.yml a change needs, from the paths it changes.
#
# Reads the changed paths on stdin, one per line, and prints:
#
#   tests=true|false          false when every changed path is documentation,
#                             which no test job of ci.yml reads.
#
# No paths at all (an empty list, or an API limit hit) counts as a change to
# everything (tests=true).
set -euo pipefail

DOCS='(\.md$|^docs/|^slides\.html$|^LICENSE$|^\.github/workflows/pages\.yml$)'

paths=$(grep -v '^$' || true)
if [ -z "$paths" ]; then
  echo "tests=true"
  exit 0
fi

if grep -qvE "$DOCS" <<< "$paths"; then
  echo "tests=true"
else
  echo "tests=false"
fi
