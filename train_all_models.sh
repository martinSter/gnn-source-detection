#!/bin/bash

# Run with './train_all_models.sh'

# -------- GENERAL CONFIGURATION --------
# Network config file
NWK="nwk/karate.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
#SEED=17942923487261980178
echo "Generated 64-bit seed: $SEED"

# -------- COMMON PARAMETERS --------
COMMON_PARAMS='{
  "BATCH_SIZE": 128,
  "BETA": 1.3,
  "SIGMA": 0.0,
  "FEATURE_AUGMENTATION": false,
  "LEARNING_RATE": 0.001,
  "NEPOCHS": 500,
  "NU": 1.0,
  "PATIENCE": 5,
  "SIM_PER_SEED": 500,
  "T": 0.85,
  "SAMPLED_T": false
}'

# -------- MODEL-SPECIFIC PARAMETERS --------
PARAMS_IGCN=$(echo "$COMMON_PARAMS" | python3 -c "
import json, sys
p = json.load(sys.stdin)
p.update({'MODEL': 'IGCN', 'LAYERS': 5, 'HIDDEN_CHANNELS': 128, 'DROPOUT_RATE': 0.1})
print(json.dumps(p, indent=2))
")
PARAMS_DONG=$(echo "$COMMON_PARAMS" | python3 -c "
import json, sys
p = json.load(sys.stdin)
p.update({'MODEL': 'DONG', 'LAYERS': 5, 'HIDDEN_CHANNELS': 128, 'DROPOUT_RATE': 0.1})
print(json.dumps(p, indent=2))
")
PARAMS_SHAH=$(echo "$COMMON_PARAMS" | python3 -c "
import json, sys
p = json.load(sys.stdin)
p.update({'MODEL': 'SHAH', 'LAYERS': 5, 'HIDDEN_CHANNELS': 128, 'DROPOUT_RATE': 0.1, 'BATCH_NORMALIZATION': True, 'SKIP': True, 'ACTIVATION': 'leaky_relu'})
print(json.dumps(p, indent=2))
")
PARAMS_HADDAD=$(echo "$COMMON_PARAMS" | python3 -c "
import json, sys
p = json.load(sys.stdin)
p.update({'MODEL': 'HADDAD', 'LAYERS': 5, 'HIDDEN_CHANNELS': 128, 'DROPOUT_RATE': 0.1, 'AGGREGATION': 'max'})
print(json.dumps(p, indent=2))
")
PARAMS_MLP=$(echo "$COMMON_PARAMS" | python3 -c "
import json, sys
p = json.load(sys.stdin)
p.update({'MODEL': 'MLP', 'LAYERS': 5, 'HIDDEN_CHANNELS': 128, 'DROPOUT_RATE': 0.1})
print(json.dumps(p, indent=2))
")

# -------- RUN MODELS --------
for MODEL in IGCN DONG SHAH HADDAD MLP; do
  # Select the right parameter set
  PARAMS_VAR="PARAMS_$MODEL"
  PARAMS="${!PARAMS_VAR}"
  # Create the log file
  LOGFILE="$LOG_DIR/run_${MODEL}.log"
  # Output to console
  echo "============================"
  echo "Running model: $MODEL"
  echo "Parameters:"
  echo "$PARAMS"
  echo "============================"
  # Run python script
  # Save output in log file but keep printing to console (with 'tee')
  python3 -u -m sourcedet.run_training --nwk "$NWK" --params "$PARAMS" --seed "$SEED" 2>&1 | tee "$LOGFILE"
done
echo "============================"
echo "All models trained."