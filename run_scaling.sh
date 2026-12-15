#!/bin/bash
# Run with './run_scaling.sh SHAH 3'
# -------- GENERAL CONFIGURATION --------
# Used for log file naming
NETWORK="karate"
# Network config file
NWK="nwk/${NETWORK}.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- CHECK ARGUMENTS --------
if [ -z "$1" ]; then
  echo "Usage: ./run_scaling.sh <MODEL> <N_RUNS>"
  echo "Available models: IGCN, DONG, SHAH, HADDAD, MLP, MLPGLOBAL"
  exit 1
fi
MODEL="$1"
N_RUNS="${2:-1}"  # Default to 1 if not specified

# -------- VARIABLE PARAMETER --------
SIMSs=(50 500 5000 10000)

# -------- LOOP OVER RUNS --------
for RUN in $(seq 1 $N_RUNS); do

  # -------- GENERATE SEED --------
  SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
  echo "Generated 64-bit seed: $SEED"

  # -------- LOOP OVER SIM_PER_SEED --------
  for SIMS in "${SIMSs[@]}"; do
    PARAMS=$(python3 -c '
import json
p = {
  "MODEL": "'"$MODEL"'",
  "BATCH_SIZE": 128,
  "BETA": 1.3,
  "SIGMA": 0.0,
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
  "ACTIVATION": "leaky_relu",
  "AGGREGATION": "max"
}
print(json.dumps(p, indent=2))
')

    LOGFILE="$LOG_DIR/run_${MODEL}_sims${SIMS}_run${RUN}.log"
    echo "============================"
    echo "Running model: $MODEL | SIM_PER_SEED: $SIMS | Run: $RUN / $N_RUNS"
    echo "Parameters:"
    echo "$PARAMS"
    echo "============================"
    python3 -u -m sourcedet.run_training --nwk "$NWK" --params "$PARAMS" --seed "$SEED" --run-name "${MODEL}_${NETWORK}_sims${SIMS}_run${RUN}" 2>&1 | tee "$LOGFILE"
    echo "============================"
    echo "Done: $MODEL | SIM_PER_SEED: $SIMS | Run: $RUN / $N_RUNS"
    echo "============================"
  done

done

echo "============================"
echo "All scaling runs complete."