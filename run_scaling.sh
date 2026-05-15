#!/bin/bash
# Run with './run_scaling.sh SHAH'
# -------- GENERAL CONFIGURATION --------
# Network config file
NWK="nwk/karate.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- CHECK ARGUMENT --------
if [ -z "$1" ]; then
  echo "Usage: ./run_scaling.sh <MODEL>"
  echo "Available models: IGCN, DONG, SHAH, HADDAD, MLP"
  exit 1
fi
MODEL="$1"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
#SEED=17942923487261980178
echo "Generated 64-bit seed: $SEED"

# -------- VARIABLE PARAMETER --------
SIMSs=(50 500 5000 10000)

# -------- LOOP OVER SIM_PER_SEED --------
for SIMS in "${SIMSs[@]}"; do
  PARAMS=$(python3 -c '
import json
p = {
  "MODEL": "'"$MODEL"'",
  "BATCH_SIZE": 128,
  "BETA": 1.3,
  "BATCH_NORMALIZATION": True,
  "DROPOUT_RATE": 0.1,
  "FEATURE_AUGMENTATION": False,
  "HIDDEN_CHANNELS": 16,
  "LAYERS": 5,
  "LEARNING_RATE": 0.001,
  "NEPOCHS": 500,
  "NU": 1.0,
  "PATIENCE": 5,
  "SIM_PER_SEED": '"$SIMS"',
  "SKIP": True,
  "T": 0.85,
  "SAMPLED_T": False,
  "ACTIVATION": "leaky_relu"
}
print(json.dumps(p, indent=2))
')

  LOGFILE="$LOG_DIR/run_${MODEL}_sims${SIMS}.log"
  echo "============================"
  echo "Running model: $MODEL | SIM_PER_SEED: $SIMS"
  echo "Parameters:"
  echo "$PARAMS"
  echo "============================"
  python3 -u -m sourcedet.run_training --nwk "$NWK" --params "$PARAMS" --seed "$SEED" 2>&1 | tee "$LOGFILE"
  echo "============================"
  echo "Done: $MODEL | SIM_PER_SEED: $SIMS"
  echo "============================"
done

echo "============================"
echo "All scaling runs complete."