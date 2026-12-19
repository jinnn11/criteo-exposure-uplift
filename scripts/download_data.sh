#!/usr/bin/env bash
# Download Criteo Uplift Prediction Dataset v2.1 from Criteo's own Hugging Face
# copy and verify its SHA-256. Exits non-zero on any failure or hash mismatch.
#
# The landing page's go.criteo.net link is dead (404 / unresolvable Azure host),
# so the Hugging Face resolve URL is the official source. It answers with a 302
# to the Xet CDN, hence curl -L.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${ROOT}/data/raw"
FILE="criteo-research-uplift-v2.1.csv.gz"
URL="https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/${FILE}"
EXPECTED_SHA256="2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
EXPECTED_BYTES=311422618

mkdir -p "${RAW_DIR}"
DEST="${RAW_DIR}/${FILE}"

sha_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

if [[ -f "${DEST}" ]] && [[ "$(sha_of "${DEST}")" == "${EXPECTED_SHA256}" ]]; then
  echo "Already present and verified: ${DEST}"
  exit 0
fi

TMP="${DEST}.part"
echo "Downloading ${URL}"
curl -L --fail --retry 3 --retry-delay 5 -o "${TMP}" "${URL}"

ACTUAL_BYTES=$(wc -c < "${TMP}" | tr -d '[:space:]')
if [[ "${ACTUAL_BYTES}" -ne "${EXPECTED_BYTES}" ]]; then
  echo "Size mismatch: got ${ACTUAL_BYTES} bytes, expected ${EXPECTED_BYTES}" >&2
  exit 1
fi

ACTUAL_SHA256="$(sha_of "${TMP}")"
if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
  echo "SHA-256 mismatch: got ${ACTUAL_SHA256}, expected ${EXPECTED_SHA256}" >&2
  exit 1
fi

mv "${TMP}" "${DEST}"
echo "$(sha_of "${DEST}")  ${DEST}"
echo "Verified: ${DEST}"
