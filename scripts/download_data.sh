#!/bin/bash
set -euo pipefail

SHARED="${DATASET_DIR:-/Volumes/AIFlowDev/RobotFlowLabs/datasets}"

echo "BORZOI dataset gate"
echo "Shared volume: ${SHARED}"

if [ ! -d "${SHARED}" ]; then
  echo "ERROR: shared dataset volume is not mounted."
  exit 1
fi

declare -a CHECKS=(
  "wave10_staging/visdrone|VisDrone"
  "MM-UAV|MM-UAV"
  "UAVDT|UAVDT"
  "DroneVehicle|DroneVehicle"
  "SeaDronesSee|SeaDronesSee"
  "Mega-UAV|1.8M Mega UAV"
)

missing=0
for entry in "${CHECKS[@]}"; do
  path="${entry%%|*}"
  label="${entry##*|}"
  if find "${SHARED}" -maxdepth 3 -iname "*${path}*" | grep -q .; then
    echo "[FOUND] ${label}"
  else
    echo "[MISSING] ${label}"
    missing=$((missing + 1))
  fi
done

echo
echo "Downloads remain disabled until the dataset gate is opened."
echo "Missing datasets: ${missing}"
