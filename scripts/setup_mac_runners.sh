#!/usr/bin/env bash
# Register and start self-hosted Apple Silicon macOS GitHub Actions runners
# for sofeikov/densor under the isolated `ci-runner` user, matching the
# existing `/Users/ci-runner/actions-runner*` LaunchDaemon convention.
#
# Note: Personal GitHub accounts (`sofeikov`) scope self-hosted runners to a
# single repository (organization-wide runner groups require a GitHub Org), so
# `sofeikov/densor` registers its own `densor-mac` runners alongside
# `sofeikov/hotkernels`'s runners.
#
# Usage:
#   sudo ./scripts/setup_mac_runners.sh [COUNT]
#
# Optional env vars:
#   REPO             Target GitHub repo (default: sofeikov/densor)
#   RUNNER_LABEL     Custom runner label (default: densor-mac)
#   RUNNER_USER      macOS user account for runners (default: ci-runner)
#   RUNNER_REG_TOKEN Pre-minted registration token (otherwise fetched via `gh`)
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo: sudo $0 $*" >&2
  exit 1
fi

COUNT="${1:-3}"
REPO="${REPO:-sofeikov/densor}"
LABEL="${RUNNER_LABEL:-densor-mac}"
RUNNER_USER="${RUNNER_USER:-ci-runner}"
RUNNER_HOME=$(dscl . -read "/Users/$RUNNER_USER" NFSHomeDirectory 2>/dev/null | awk '{print $2}' || echo "/Users/$RUNNER_USER")
HOST_NAME=$(scutil --get ComputerName 2>/dev/null || hostname -s)
HOST_SLUG=$(echo "$HOST_NAME" | tr '[:upper:] ' '[:lower:]-' | tr -cd 'a-z0-9-')
GH_USER="${SUDO_USER:-sofeikov}"

if ! id "$RUNNER_USER" >/dev/null 2>&1; then
  echo "User $RUNNER_USER does not exist." >&2
  exit 1
fi

if [ -n "${RUNNER_REG_TOKEN:-}" ]; then
  REG_TOKEN="$RUNNER_REG_TOKEN"
else
  REG_TOKEN=$(sudo -u "$GH_USER" gh api "repos/$REPO/actions/runners/registration-token" -X POST --jq '.token')
fi

if [ -z "$REG_TOKEN" ]; then
  echo "Failed to obtain runner registration token." >&2
  exit 1
fi

ARCH=$(uname -m)
if [ "$ARCH" = "arm64" ]; then
  RUNNER_ARCH="osx-arm64"
else
  RUNNER_ARCH="osx-x64"
fi

TARBALL="/tmp/actions-runner-${RUNNER_ARCH}.tar.gz"
RUNNER_VERSION=$(curl -fsSL "https://api.github.com/repos/actions/runner/releases/latest" | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"].lstrip("v"))')
URL="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-${RUNNER_ARCH}-${RUNNER_VERSION}.tar.gz"

echo "Downloading GitHub Actions runner v${RUNNER_VERSION} (${RUNNER_ARCH})..."
curl -fsSL "$URL" -o "$TARBALL"

for idx in $(seq 1 "$COUNT"); do
  DIR="$RUNNER_HOME/densor-runner-$idx"
  PLIST="/Library/LaunchDaemons/com.densor.actions-runner-$idx.plist"
  NAME="${HOST_SLUG:-mac}-densor-$idx"

  if [ -f "$PLIST" ]; then
    launchctl bootout system "$PLIST" 2>/dev/null || launchctl unload "$PLIST" 2>/dev/null || true
  fi

  mkdir -p "$DIR"
  tar xzf "$TARBALL" -C "$DIR"
  chown -R "$RUNNER_USER:staff" "$DIR"

  echo "Configuring runner $NAME in $DIR..."
  sudo -u "$RUNNER_USER" -H bash -lc "
    cd '$DIR'
    ./config.sh --unattended \
      --url 'https://github.com/$REPO' \
      --token '$REG_TOKEN' \
      --name '$NAME' \
      --labels '$LABEL' \
      --work '_work' \
      --replace
  "

  cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>com.densor.actions-runner-$idx</string>
    <key>UserName</key><string>$RUNNER_USER</string>
    <key>WorkingDirectory</key><string>$DIR</string>
    <key>ProgramArguments</key>
    <array><string>$DIR/run.sh</string></array>
    <key>EnvironmentVariables</key>
    <dict>
        <key>HOME</key><string>$RUNNER_HOME</string>
        <key>PATH</key><string>$RUNNER_HOME/.local/bin:/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    </dict>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>StandardOutPath</key><string>$DIR/runner.out.log</string>
    <key>StandardErrorPath</key><string>$DIR/runner.err.log</string>
</dict>
</plist>
EOF
  chown root:wheel "$PLIST"
  chmod 644 "$PLIST"
  launchctl bootstrap system "$PLIST" 2>/dev/null || launchctl load -w "$PLIST"
  echo "Started $PLIST"
done

rm -f "$TARBALL"

cat <<EOF

All $COUNT runners ($LABEL) are registered and running for $REPO.

Next (one-time) step so CI routes macOS jobs to $LABEL when online and falls back to macos-latest otherwise:
  Create a fine-grained PAT on $REPO with Repository Permissions -> Administration: Read
  gh secret set RUNNER_STATUS_TOKEN -R $REPO
EOF
