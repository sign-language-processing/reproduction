#!/usr/bin/env bash
# Populate the shared Modal Volume `datasets`:
#   /datasets/perusil-aec/portal  the five files of the PUCP portal release hdl:20.500.12534/HDOAGH
#   /datasets/pucp-dgi            PUCP-DGI videos and SRTs from the authors' repository (pinned commit)
# and write a SHA-256 manifest for each. Safe to re-run: files are overwritten.
#
# Usage: data.sh DIR
#   DIR  local folder holding the five portal files (the AEC folder of the download)
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
modal="${here}/../../.agents/skills/reproduce-paper/scripts/modal_repro_sign.sh"

for name in 2020-2021_LSP_peru1235_videos.rar XXXX_LSP_peru1235_SRT.rar XXXX_LSP_peru1235_dict.json \
  XXXX_LSP_peru1235_keypoints.rar XXXX_LSP_peru1235_meta.AEC.xlsx; do
  "${modal}" volume put --force datasets "$1/${name}" "perusil-aec/portal/${name}"
done
"${modal}" run "${here}/modal_app.py::manifest" --slug perusil-aec
"${modal}" run "${here}/modal_app.py::populate_pucp"
