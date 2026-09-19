#!/usr/bin/env bash
# Run the env's tests twice: against our local verifiers, and against the older build that
# Prime Hosted Training ships (0.2.2.dev6 as of 2026-09-19; read the real version from the
# env-server log in the dashboard if this ever drifts). Free, offline after the first run.
# Usage: scripts/test_hosted_compat.sh [hosted-version]
set -euo pipefail
cd "$(dirname "$0")/.."
HOSTED="${1:-0.2.2.dev6}"
SITE="$PWD/.hosted-site/$HOSTED"  # absolute: child processes (tool servers) run in other directories
if [ ! -d "$SITE/verifiers" ]; then
  uv pip install --python 3.12 --target "$SITE" "verifiers==$HOSTED" --no-deps --prerelease allow -q
fi
set -a; [ -f .env ] && source .env; set +a
echo "=== local verifiers"
uv run pytest environments/causal_gym_arms/tests -q -p no:cacheprovider
echo "=== hosted verifiers $HOSTED"
PYTHONPATH="$SITE" uv run pytest environments/causal_gym_arms/tests -q -p no:cacheprovider
