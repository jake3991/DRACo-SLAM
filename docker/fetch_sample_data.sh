#!/bin/bash
# Download the DRACo-SLAM sample bag (3.0 GB, Google Drive id 1FyQxVwVZbaGT_OypRuzX4nm1dPCfsJh5)
# into $1 (default /data). Skips the download if the bag is already there with the full size.
set -e
DEST=${1:-/data}
ID=1FyQxVwVZbaGT_OypRuzX4nm1dPCfsJh5
BAG=$DEST/sample_data_three_robot.bag
mkdir -p "$DEST"
if [ -f "$BAG" ] && [ "$(stat -c %s "$BAG")" -gt 3000000000 ]; then
    echo "[fetch] $BAG already present"; exit 0
fi
# Google Drive serves a "can't scan for viruses" page for large files; take its uuid/confirm token.
PAGE=$(curl -sL "https://drive.google.com/uc?export=download&id=$ID")
UUID=$(echo "$PAGE" | grep -oE 'name="uuid" value="[^"]*"' | sed 's/.*value="//;s/"//')
echo "[fetch] downloading sample_data_three_robot.bag (3.0 GB) ..."
curl -L --fail -o "$BAG.part" \
    "https://drive.usercontent.google.com/download?id=$ID&export=download&confirm=t${UUID:+&uuid=$UUID}"
mv "$BAG.part" "$BAG"
ls -la "$BAG"
