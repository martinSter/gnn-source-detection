#!/bin/bash

# -------- CONFIGURATION --------
PARENT_DIR="KARATE"  # Change this to your desired parent directory under "data/"
BASE_PATH="data/$PARENT_DIR"
METHODS="GNN,RANDOM,JORDAN,BETWEENNESS,SME,MCS"
# Optional: override beta and sigma (leave empty to use training beta)
BETA=""
SIGMA="0.0"

# -------- RUN INFERENCE --------
if [ ! -d "$BASE_PATH" ]; then
  echo "Directory '$BASE_PATH' does not exist."
  exit 1
fi

for SUBDIR in "$BASE_PATH"/*/; do
  if [ -d "$SUBDIR" ]; then
    # Remove the "data/" prefix from the path
    REL_PATH="${SUBDIR#data/}"

    echo "============================"
    echo "Running inference on: $REL_PATH"
    echo "Methods: $METHODS"
    echo "============================"

    # Build command depending on whether beta is overridden or not
    if [ -z "$BETA" ]; then
      python3 -u -m sourcedet.run_inference "$REL_PATH" \
        --methods "$METHODS"
    else
      python3 -u -m sourcedet.run_inference "$REL_PATH" \
        --beta "$BETA" \
        --sigma "$SIGMA" \
        --methods "$METHODS"
    fi

  fi
done

echo "============================"
echo "Inference complete for all subdirectories in: $PARENT_DIR"