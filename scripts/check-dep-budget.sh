#!/usr/bin/env bash
# The dependency budget, made executable.
#
# Three rules from PLAN.md section 4.3:
#
#   1. A database, object store, TUI, terminal or Bevy dependency is never in
#      the default closure, and never in the manifest outside a feature.
#   2. A cloud SDK is never in the default closure and is optional when
#      declared: the AWS and Google SDKs are kept, behind `bedrock` and
#      `vertexai`, which is the Phase 4 decision, not an exception to the rule.
#   3. The default closure stays at or below BUDGET crates, and every feature
#      that pulls a dependency is listed below with a ceiling.
#
# A closure is measured the way a consumer sees it: `cargo tree --edges normal`
# for what a dependent links, and `--edges normal,build` for what it must also
# compile. Both are counted by crate name, including this package.
#
# A ceiling is a measured number, not a round one. When the closure moves, the
# change is deliberate: update the number in the same commit and say why in the
# message. That is the whole point of rule 3, so never widen a ceiling to get a
# build green.
#
# Run from the repository root:
#
#     scripts/check-dep-budget.sh            # everything
#     scripts/check-dep-budget.sh --quick    # skip the per-feature table
set -euo pipefail

cd "$(dirname "$0")/.."

BUDGET=153
BUILD_BUDGET=190

# Crates that may never appear in the default closure, matched against the
# names `cargo tree` prints. `aws-lc-rs` is rustls's crypto, not an AWS SDK, so
# the cloud-SDK entries name the SDK crates rather than the `aws` prefix.
FORBIDDEN=(
  # Databases and drivers.
  sqlite libsqlite3-sys rusqlite sqlx diesel postgres tokio-postgres
  mongodb neo4j qdrant milvus lancedb surrealdb redis rocksdb sled
  # Object stores and analytical engines that bring a database with them.
  datafusion arrow arrow-array aws-sdk-s3
  # TUI, terminal and windowing.
  ratatui crossterm termion cursive tui
  bevy bevy_app bevy_ecs bevy_render bevy_winit
  # Cloud SDKs: optional only, checked separately below.
  aws-config aws-sdk-bedrockruntime aws-smithy-eventstream
  aws-smithy-runtime-api aws-smithy-types
  google-cloud-aiplatform-v1 google-cloud-auth google-cloud-gax
)

# Forbidden everywhere: forbidden plus the cloud SDKs, which rule 2 lets stay
# in the manifest but never in the default closure.
forbidden_in_closure() {
  local name=$1
  case "$name" in aws-config|aws-sdk-*|aws-smithy-*|google-cloud-*) return 1 ;; esac
  local forbidden
  for forbidden in "${FORBIDDEN[@]}"; do
    [ "$name" = "$forbidden" ] && return 0
  done
  return 1
}

# A cloud SDK may be declared, but only behind a feature.
cloud_sdk() {
  case "$1" in aws-config|aws-sdk-*|aws-smithy-*|google-cloud-*) return 0 ;; esac
  return 1
}

# One closure, counted by crate name with versions folded together.
closure() {
  cargo tree --prefix none "$@" 2>/dev/null | sed 's/ v.*//; s/ (\*)$//' | sort -u
}

failures=0
fail() {
  echo "check-dep-budget: $*" >&2
  failures=$((failures + 1))
}

default=$(closure --edges normal)
default_count=$(printf '%s\n' "$default" | wc -l | tr -d ' ')
with_build=$(closure --edges normal,build)
with_build_count=$(printf '%s\n' "$with_build" | wc -l | tr -d ' ')

echo "default closure: $default_count (budget $BUDGET)"
echo "with build:      $with_build_count (budget $BUILD_BUDGET)"

[ "$default_count" -le "$BUDGET" ] ||
  fail "the default closure is $default_count crates, over the $BUDGET budget"
[ "$with_build_count" -le "$BUILD_BUDGET" ] ||
  fail "the closure including build dependencies is $with_build_count crates, over the $BUILD_BUDGET budget"

while read -r name; do
  [ -n "$name" ] || continue
  forbidden_in_closure "$name" && fail "forbidden dependency in the default closure: $name"
done <<<"$default"

# Rule 2, from the manifest rather than the closure: a cloud SDK declared but
# not optional would arrive in every build.
while read -r name optional; do
  [ -n "$name" ] || continue
  if cloud_sdk "$name" && [ "$optional" != "optional" ]; then
    fail "cloud SDK \`$name\` is declared without \`optional = true\`"
  fi
  if ! cloud_sdk "$name" && [ "$optional" = "optional" ] && forbidden_in_closure "$name"; then
    fail "forbidden dependency \`$name\` is declared; it must not be in the manifest at all"
  fi
done <<EOF
$(cargo metadata --format-version 1 --no-deps | python3 -c '
import json, sys
root = json.load(sys.stdin)["packages"][0]
for dep in root["dependencies"]:
    # Dev-only entries never reach a consumer.
    if dep["kind"] == "dev":
        continue
    print(dep["name"], "optional" if dep["optional"] else "required")
')
EOF

# Rule 3: every feature that pulls a dependency, with its measured ceiling.
# `--no-default-features` makes the number the feature's own cost, not a
# feature layered on the default set.
declare -A CEILING=(
  [bedrock]=170
  [candle]=201
  [epub]=116
  [fastembed]=191
  [fastembed-hf-hub]=191
  [fastembed-ort-download-binaries]=191
  [gemini-grpc]=143
  [native-tls]=140
  [pdf]=135
  [reqwest]=130
  [reqwest-middleware-native-tls]=130
  [reqwest-middleware-rustls]=130
  [rmcp]=117
  [rustls]=143
  [socks]=127
  [test-utils]=105
  [vertexai]=194
  [websocket-backend]=109
)

if [ "${1:-}" != "--quick" ]; then
  # Discovered, not restated: a feature that pulls a dependency and is missing
  # from CEILING is a cost nobody agreed to.
  pulling=$(python3 - <<'PY'
import re, pathlib
lines = pathlib.Path("Cargo.toml").read_text().splitlines()
start = lines.index("[features]")
end = next(i for i in range(start + 1, len(lines))
           if lines[i].startswith("[") and not lines[i].startswith("[features"))
body = "\n".join(lines[start:end])
# A feature entry is `name = [...]`, possibly spanning lines until `]`.
for m in re.finditer(r"^([a-z0-9_-]+) = (\[.*?\]|\[.*?^\]|\[[^\]]*\])", body, re.M | re.S):
    name, rhs = m.group(1), m.group(2)
    if "dep:" in rhs:
        print(name)
PY
)
  while read -r feature; do
    [ -n "$feature" ] || continue
    if [ -z "${CEILING[$feature]:-}" ]; then
      fail "feature \`$feature\` pulls a dependency but has no ceiling in this script"
      continue
    fi
    measured=$(closure --edges normal --no-default-features --features "$feature" | wc -l | tr -d ' ')
    echo "feature $feature: $measured (ceiling ${CEILING[$feature]})"
    if [ "$measured" -gt "${CEILING[$feature]}" ]; then
      fail "feature \`$feature\` closes over $measured crates, over its ${CEILING[$feature]} ceiling"
    fi
  done <<<"$pulling"
else
  echo "skipping the per-feature table (--quick)"
fi

if [ "$failures" -ne 0 ]; then
  echo "check-dep-budget: $failures failure(s)" >&2
  exit 1
fi
echo "check-dep-budget: ok"
