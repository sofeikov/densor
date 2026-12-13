#!/usr/bin/env bash
# Decides which jobs of ci.yml a change needs, from the paths it changes.
#
# Reads the changed paths on stdin, one per line, and prints:
#
#   tests=true|false          false when every changed path is documentation,
#                             which no test job of ci.yml reads.
#   frontend=true|false       true when frontend sources, built dashboard static
#                             assets, dashboard schemas, schema export script,
#                             or CI scope/workflow files change.
#
# No paths at all (an empty list, or an API limit hit) counts as a change to
# everything (tests=true, frontend=true).
set -euo pipefail

DOCS='(\.md$|^docs/|^slides\.html$|^LICENSE$|^\.github/workflows/pages\.yml$)'
FRONTEND='(^frontend/|^densor/dashboard/static/|^densor/dashboard/schemas\.py$|^scripts/export_dashboard_schema\.py$|^\.github/workflows/ci\.yml$|^\.github/scripts/ci-scope\.sh$)'

paths=$(grep -v '^$' || true)
if [ -z "$paths" ]; then
  echo "tests=true"
  echo "frontend=true"
  exit 0
fi

if grep -qvE "$DOCS" <<< "$paths"; then
  echo "tests=true"
else
  echo "tests=false"
fi

if grep -qE "$FRONTEND" <<< "$paths"; then
  echo "frontend=true"
else
  echo "frontend=false"
fi
