#!/bin/bash

# Run with './run_once.sh'

# -------- GENERAL CONFIGURATION --------
# Network config file
NWK="nwk/iceland.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- SPECIFIC PARAMETERS --------
PARAMS='{
  "AGGREGATION": "sum",
  "BATCH_NORMALIZATION": true,
  "BATCH_SIZE": 128,
  "BETA": 8.5,
  "DROPOUT_RATE": 0.2,
  "EMBED_DIM_PREPROCESS": 64,
  "FEATURE_AUGMENTATION": false,
  "HIDDEN_CHANNELS": 64,
  "LAYERS": 5,
  "LEARNING_RATE": 0.001,
  "NEPOCHS": 500,
  "NU": 1.0,
  "PATIENCE": 5,
  "POSTPROCESSING_LAYERS": 0,
  "PREPROCESSING_LAYERS": 0,
  "SIM_PER_SEED": 100,
  "SKIP": true,
  "T": 2.0
}'

# Create the log file
LOGFILE="$LOG_DIR/run_once.log"

# Output to console
echo "Running with parameters:"
echo "$PARAMS"

# Run python script
# Save output in log file but keep printing to console (with 'tee')
python3 -u run_training.py --nwk "$NWK" --params "$PARAMS" 2>&1 | tee "$LOGFILE"
