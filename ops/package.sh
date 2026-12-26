#!/usr/bin/env bash
# Run after python -m ops.check in a clean checkout.
set -euo pipefail
git diff --exit-code HEAD -- .
sha256sum -c MANIFEST.sha256
mkdir -p build
git archive --format=zip --prefix=ReturnGuard/ --output=build/ReturnGuard.zip HEAD
(
  cd build
  sha256sum ReturnGuard.zip > ReturnGuard.zip.sha256
  sha256sum -c ReturnGuard.zip.sha256
  python -m zipfile --test ReturnGuard.zip
)
