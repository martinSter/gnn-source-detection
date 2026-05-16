#!/bin/bash
# Run with './train_one_model.sh IGCN'
# -------- GENERAL CONFIGURATION --------
# Network config file
NWK="nwk/karate.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- CHECK ARGUMENT --------
if [ -z "$1" ]; then
  echo "Usage: ./train_one_model.sh <MODEL>"
  echo "Available models: IGCN, DONG, SHAH, HADDAD, MLP"
  exit 1
fi
MODEL="$1"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
#SEED=17942923487261980178
echo "Generated 64-bit seed: $SEED"

# -------- PARAMETERS --------
PARAMS=$(python3 -c "
import json
p = {
  'MODEL': '$MODEL',
  'BATCH_SIZE': 128,
  'BETA': 1.3,
  'SIGMA': 1.0,
  'DROPOUT_RATE': 0.1,
  'FEATURE_AUGMENTATION': False,
  'HIDDEN_CHANNELS': 16,
  'LAYERS': 5,
  'LEARNING_RATE': 0.001,
  'NEPOCHS': 500,
  'NU': 1.0,
  'PATIENCE': 5,
  'SIM_PER_SEED': 200,
  'T': 0.85,
  'SAMPLED_T': False,
  'BATCH_NORMALIZATION': True,
  'SKIP': True,
  'ACTIVATION': 'leaky_relu'
}
print(json.dumps(p, indent=2))
")

# -------- RUN MODEL --------
LOGFILE="$LOG_DIR/run_${MODEL}.log"
echo "============================"
echo "Running model: $MODEL"
echo "Parameters:"
echo "$PARAMS"
echo "============================"
python3 -u -m sourcedet.run_training --nwk "$NWK" --params "$PARAMS" --seed "$SEED" 2>&1 | tee "$LOGFILE"
echo "============================"
echo "Done."