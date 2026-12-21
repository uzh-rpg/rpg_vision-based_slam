#!/bin/bash
# Fetch the EuRoC V2_01_easy data used by the demo into <data> (default ./data):
#   <data>/V2_01_easy.bag                (1.66 GB, the rosbag the README links)
#   <data>/V2_01_easy_groundtruth.csv    (mav0/state_groundtruth_estimate0/data.csv of the ASL zip)
# The old robotics.ethz.ch/~asl-datasets links in the README are dead; EuRoC is now in the ETH Research
# Collection (DOI 10.3929/ethz-b-000690084) as one zip per environment. remote_zip.py reads that zip's
# directory with HTTP range requests and streams out only the members needed. The ground truth is inside
# the nested ASL zip (883 MB), which is downloaded to <data>, unpacked for one file, and deleted.
set -euo pipefail
OUT=${1:-data}
HERE="$(cd "$(dirname "$0")" && pwd)"
URL=https://www.research-collection.ethz.ch/server/api/core/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/content
SIZE=6013384949
mkdir -p "$OUT"
if [ ! -s "$OUT/V2_01_easy.bag" ]; then
  python3 -I "$HERE/remote_zip.py" "$URL" "$SIZE" vicon_room2/V2_01_easy/V2_01_easy.bag "$OUT/V2_01_easy.bag.part"
  mv "$OUT/V2_01_easy.bag.part" "$OUT/V2_01_easy.bag"
fi
if [ ! -s "$OUT/V2_01_easy_groundtruth.csv" ]; then
  python3 -I "$HERE/remote_zip.py" "$URL" "$SIZE" vicon_room2/V2_01_easy/V2_01_easy.zip "$OUT/V2_01_easy_asl.zip"
  unzip -p "$OUT/V2_01_easy_asl.zip" mav0/state_groundtruth_estimate0/data.csv > "$OUT/V2_01_easy_groundtruth.csv"
  rm -f "$OUT/V2_01_easy_asl.zip"
fi
ls -la "$OUT"
