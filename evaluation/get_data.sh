#!/usr/bin/env bash
# Download the labeled classroom-CCTV images used for evaluation (~370 MB) into evaluation/data.
# Source: github.com/CCNUZFW/Student-behavior-detection-system (dataset/coco). Images show students:
# use them for research/evaluation only and do not republish them.
set -e
cd "$(dirname "$0")"
git clone --depth 1 --filter=blob:none --sparse https://github.com/CCNUZFW/Student-behavior-detection-system src
git -C src sparse-checkout set dataset/coco
ln -sfn src/dataset/coco data
echo "Done: $(ls data/train2017 | wc -l) train + $(ls data/val2017 | wc -l) val images"
