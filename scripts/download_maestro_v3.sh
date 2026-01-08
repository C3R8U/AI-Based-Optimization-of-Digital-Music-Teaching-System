#!/usr/bin/env bash
set -euo pipefail
DATA_ROOT="${1:-data}"
mkdir -p "${DATA_ROOT}"
echo "This script downloads MAESTRO v3.0.0 from the official Magenta storage bucket."
echo "By running it, you confirm you comply with the MAESTRO license (CC BY-NC-SA 4.0)."

BASE_URL="https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0"
cd "${DATA_ROOT}"

# Main archive is large. Adjust to your needs.
wget -c "${BASE_URL}/maestro-v3.0.0.zip"
wget -c "${BASE_URL}/maestro-v3.0.0.json"
echo "Download finished. Unzip maestro-v3.0.0.zip under ${DATA_ROOT}."
