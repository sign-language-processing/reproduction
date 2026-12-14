#!/usr/bin/env bash
# Upload the ISL recognition videos to /datasets/isl-jntuh-2022/videos on the shared
# Modal Volume and write a SHA-256 manifest there. Safe to re-run: files are overwritten.
#
# Usage: data.sh DIR
#   DIR  a local folder with one sub-folder per sign holding its videos, as extracted
#        from the zips Google Drive produces for the dataset owners' shared folder.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
modal="${here}/../../.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh"

"${modal}" volume put --force datasets "$1" isl-jntuh-2022/videos
"${modal}" run --detach "${here}/modal_app.py::manifest"
