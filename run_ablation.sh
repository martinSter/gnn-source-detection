#!/bin/bash
# Run with './run_ablation.sh'
# -------- GENERAL CONFIGURATION --------
# Model used for the ablation study
MODEL="SHAH"
# Used for log file naming
NETWORK="karate"
# Network config file
NWK="nwk/${NETWORK}.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
echo "Generated 64-bit seed: $SEED"

# -------- BASE PARAMETERS --------
# These are the defaults; each experiment below overrides one at a time.
BASE_BATCH_NORM=true
BASE_SKIP=true
BASE_DROPOUT=0.1
BASE_LAYERS=5
BASE_HIDDEN=128
BASE_ACTIVATION="leaky_relu"

# -------- HELPER FUNCTION --------
run_experiment() {
  local EXP_NAME="$1"
  local BATCH_NORM="$2"
  local SKIP="$3"
  local DROPOUT="$4"
  local LAYERS="$5"
  local HIDDEN="$6"
  local ACTIVATION="$7"

  PARAMS=$(python3 -c "
import json
p = {
  'MODEL': '$MODEL',
  'BATCH_SIZE': 128,
  'BETA': 1.3,
  'SIGMA': 0.0,
  'DROPOUT_RATE': $DROPOUT,
  'FEATURE_AUGMENTATION': False,
  'HIDDEN_CHANNELS': $HIDDEN,
  'LAYERS': $LAYERS,
  'LEARNING_RATE': 0.001,
  'NEPOCHS': 500,
  'NU': 1.0,
  'PATIENCE': 5,
  'SIM_PER_SEED': 500,
  'T': 0.85,
  'SAMPLED_T': False,
  'BATCH_NORMALIZATION': $([ "$BATCH_NORM" = "true" ] && echo "True" || echo "False"),
  'SKIP': $([ "$SKIP" = "true" ] && echo "True" || echo "False"),
  'ACTIVATION': '$ACTIVATION'
}
print(json.dumps(p, indent=2))
")

  LOGFILE="$LOG_DIR/shah_${EXP_NAME}.log"
  echo "============================"
  echo "Experiment: $EXP_NAME"
  echo "Parameters:"
  echo "$PARAMS"
  echo "============================"
  python3 -u -m sourcedet.run_training --nwk "$NWK" --params "$PARAMS" --seed "$SEED" --run-name "${MODEL}_${NETWORK}_${EXP_NAME}" 2>&1 | tee "$LOGFILE"
  echo "============================"
  echo "Done: $EXP_NAME"
  echo "============================"
}

# -------- EXPERIMENTS --------
# Baseline (all defaults)
run_experiment "baseline"            true  true  0.1 5 128 "leaky_relu"

# Turn off batch normalization
run_experiment "no_batchnorm"        false true  0.1 5 128 "leaky_relu"

# Turn off skip connections
run_experiment "no_skip"             true  false 0.1 5 128 "leaky_relu"

# Dropout rate ablation
run_experiment "dropout_0.0"         true  true  0.0 5 128 "leaky_relu"
run_experiment "dropout_0.2"         true  true  0.2 5 128 "leaky_relu"
run_experiment "dropout_0.3"         true  true  0.3 5 128 "leaky_relu"

# Number of layers ablation
run_experiment "layers_2"            true  true  0.1 2 128 "leaky_relu"
run_experiment "layers_4"            true  true  0.1 4 128 "leaky_relu"
run_experiment "layers_6"            true  true  0.1 6 128 "leaky_relu"
run_experiment "layers_8"            true  true  0.1 8 128 "leaky_relu"
run_experiment "layers_10"           true  true  0.1 10 128 "leaky_relu"

# Hidden channels ablation
run_experiment "hidden_16"           true  true  0.1 5 16  "leaky_relu"
run_experiment "hidden_32"           true  true  0.1 5 32  "leaky_relu"
run_experiment "hidden_64"           true  true  0.1 5 64  "leaky_relu"
run_experiment "hidden_256"          true  true  0.1 5 256 "leaky_relu"

# Activation function ablation
run_experiment "activation_relu"     true  true  0.1 5 128 "relu"
run_experiment "activation_prelu"    true  true  0.1 5 128 "prelu"

echo "============================"
echo "All experiments done."