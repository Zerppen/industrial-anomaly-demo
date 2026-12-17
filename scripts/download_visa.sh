#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/datasets/visa}"
RAW_DIR="$DATA_DIR/raw"
ARCHIVE="$DATA_DIR/VisA_20220922.tar"
SPLIT_FILE="$DATA_DIR/split_csv/1cls.csv"
VISA_URL="https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
SPLIT_URL="https://cdn.jsdelivr.net/gh/amazon-science/spot-diff@main/split_csv/1cls.csv"
SPLIT_API_URL="https://api.github.com/repos/amazon-science/spot-diff/contents/split_csv/1cls.csv"
PYTHON_BIN="${PYTHON:-python}"
VALIDATION_FRACTION="${VALIDATION_FRACTION:-0.2}"
SEED="${SEED:-42}"

has_official_split_header() {
  local header
  header="$(head -n 1 "$1" | tr -d '\r')"
  [[ "$header" == "object,split,label,image,mask" ]]
}

mkdir -p "$RAW_DIR" "$(dirname "$SPLIT_FILE")"
if [[ ! -f "$ARCHIVE" || "${FORCE_DOWNLOAD:-0}" == "1" ]]; then
  echo "Downloading official VisA archive (large download)..."
  curl --fail --location --retry 3 --connect-timeout 30 --max-time 21600 \
    --output "$ARCHIVE.part" "$VISA_URL"
  mv "$ARCHIVE.part" "$ARCHIVE"
else
  echo "Archive already exists; skipping download: $ARCHIVE"
fi

# Compare against S3's current object size and validate the tar index before extraction.
EXPECTED_BYTES="$(curl --fail --silent --show-error --head --location "$VISA_URL" \
  | awk 'tolower($1) == "content-length:" { value=$2 } END { gsub("\\r", "", value); print value }')"
if [[ ! "$EXPECTED_BYTES" =~ ^[0-9]+$ ]]; then
  echo "Could not read the official archive Content-Length from S3." >&2
  exit 1
fi
ACTUAL_BYTES="$(wc -c < "$ARCHIVE" | tr -d '[:space:]')"
if [[ "$ACTUAL_BYTES" != "$EXPECTED_BYTES" ]]; then
  echo "VisA archive size mismatch: expected $EXPECTED_BYTES bytes, got $ACTUAL_BYTES bytes." >&2
  echo "Remove $ARCHIVE and rerun this script to retry the download." >&2
  exit 1
fi
echo "Archive size verified: $ACTUAL_BYTES bytes. Checking tar index..."
tar -tf "$ARCHIVE" >/dev/null

if [[ ! -f "$SPLIT_FILE" || "${FORCE_DOWNLOAD:-0}" == "1" ]]; then
  echo "Downloading the official 1-class split definition..."
  if ! curl --fail --location --retry 3 --connect-timeout 30 --max-time 300 \
    --output "$SPLIT_FILE.part" "$SPLIT_URL"; then
    echo "CDN download failed; retrying the canonical GitHub API raw endpoint..." >&2
    curl --fail --location --retry 3 --connect-timeout 30 --max-time 300 \
      --header "Accept: application/vnd.github.raw" \
      --output "$SPLIT_FILE.part" "$SPLIT_API_URL"
  fi
  if ! has_official_split_header "$SPLIT_FILE.part"; then
    echo "Downloaded split file does not have the official 1-class CSV header." >&2
    rm -f "$SPLIT_FILE.part"
    exit 1
  fi
  mv "$SPLIT_FILE.part" "$SPLIT_FILE"
else
  echo "Split CSV already exists; skipping download: $SPLIT_FILE"
fi
if ! has_official_split_header "$SPLIT_FILE"; then
  echo "Existing split CSV has an unexpected header: $SPLIT_FILE" >&2
  echo "The file was not downloaded again. Remove it or set FORCE_DOWNLOAD=1 to replace it." >&2
  exit 1
fi

if [[ ! -f "$RAW_DIR/.extracted" || "${FORCE_DOWNLOAD:-0}" == "1" ]]; then
  echo "Extracting VisA archive..."
  tar -xf "$ARCHIVE" -C "$RAW_DIR"
  touch "$RAW_DIR/.extracted"
fi
ANNOTATION_FILE="$(find "$RAW_DIR" -type f -name image_anno.csv -print -quit)"
if [[ -z "$ANNOTATION_FILE" ]]; then
  echo "Could not find image_anno.csv under $RAW_DIR. Check the archive extraction." >&2
  exit 1
fi
VISA_ROOT="$(dirname "$(dirname "$ANNOTATION_FILE")")"
"$PYTHON_BIN" "$ROOT_DIR/scripts/prepare_visa.py" \
  --source-root "$VISA_ROOT" \
  --split-file "$SPLIT_FILE" \
  --output-root "$DATA_DIR/1cls" \
  --validation-fraction "$VALIDATION_FRACTION" \
  --seed "$SEED"
echo "VisA is prepared at $DATA_DIR/1cls"
