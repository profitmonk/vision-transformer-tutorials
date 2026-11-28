#!/usr/bin/env bash
# Run the sync tests against a local S3-compatible server (moto), no cloud.
#
#   testing/s3-local.sh [extra cargo test args]
#
# Installs moto[server] into a virtualenv (default: testing/.moto-venv, or
# $MOTO_VENV), starts it on a free port, creates a bucket, and runs
# `cargo test --test sync` with the S3 variables set. moto supports
# conditional PUT (If-None-Match / If-Match), which ref CAS requires.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${MOTO_VENV:-testing/.moto-venv}"
PORT="${MOTO_PORT:-5077}"
if [ ! -x "$VENV/bin/moto_server" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q 'moto[server]'
fi
"$VENV/bin/moto_server" -H 127.0.0.1 -p "$PORT" >/dev/null 2>&1 &
MOTO_PID=$!
trap 'kill $MOTO_PID 2>/dev/null || true' EXIT
for _ in $(seq 50); do curl -sf "http://127.0.0.1:$PORT/" >/dev/null && break; sleep 0.2; done
curl -sf -X PUT "http://127.0.0.1:$PORT/ledger-test" >/dev/null
export AWS_ENDPOINT_URL="http://127.0.0.1:$PORT" AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_REGION=us-east-1
export LEDGER_TEST_S3_BUCKET=ledger-test NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
cargo test -p ledger-core --test sync "$@"
