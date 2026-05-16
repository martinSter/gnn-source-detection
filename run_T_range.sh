#!/bin/bash
# Run with './run_T_range.sh SHAH'
# -------- GENERAL CONFIGURATION --------
# Used for log file naming
NETWORK="karate"
# Network config file
NWK="nwk/${NETWORK}.yaml"
# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# -------- CHECK ARGUMENT --------
if [ -z "$1" ]; then
  echo "Usage: ./run_T_range.sh <MODEL>"
  echo "Available models: IGCN, DONG, SHAH, HADDAD, MLP, MLPGLOBAL"
  exit 1
fi
MODEL="$1"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
#SEED=17942923487261980178
echo "Generated 64-bit seed: $SEED"

# -------- VARIABLE PARAMETER --------
Ts=(0.2125 0.4250 0.6375 0.8500 1.0625 1.2750 1.4875 1.7000 1.9125 2.1250 2.3375 2.5500 2.7625 2.9750 3.1875 3.4000) # Karate
#Ts=(0.085 0.170 0.255 0.340 0.425 0.510 0.595 0.680 0.765 0.850 0.935 1.020 1.105 1.190 1.275 1.360) # Iceland
#Ts=(0.55 1.10 1.65 2.20 2.75 3.30 3.85 4.40 4.95 5.50 6.05 6.60 7.15 7.70 8.25 8.80) # Dolphin
#Ts=(0.875 1.750 2.625 3.500 4.375 5.250 6.125 7.000 7.875 8.750 9.625 10.500 11.375 12.250 13.125 14.000) # Fraternity
#Ts=(0.875 1.750 2.625 3.500 4.375 5.250 6.125 7.000 7.875 8.750 9.625 10.500 11.375 12.250 13.125 14.000) # Workplace
#Ts=(1.875 3.750 5.625 7.500 9.375 11.250 13.125 15.000 16.875 18.750 20.625 22.500 24.375 26.250 28.125 30.000) # High School (2013)
#Ts=(2.625 5.250 7.875 10.500 13.125 15.750 18.375 21.000 23.625 26.250 28.875 31.500 34.125 36.750 39.375 42.000) # High School (2010)

# -------- LOOP OVER Ts --------
for T in "${Ts[@]}"; do
  PARAMS=$(python3 -c '
import json
p = {
  "MODEL": "'"$MODEL"'",
  "BATCH_SIZE": 128,
  "BETA": 1.3,
  "SIGMA": 0.0,
  "DROPOUT_RATE": 0.1,
  "FEATURE_AUGMENTATION": False,
  "HIDDEN_CHANNELS": 16,
  "LAYERS": 5,
  "LEARNING_RATE": 0.001,
  "NEPOCHS": 500,
  "NU": 1.0,
  "PATIENCE": 5,
  "SIM_PER_SEED": 500,
  "SKIP": True,
  "T": '"$T"',
  "SAMPLED_T": False,
  "BATCH_NORMALIZATION": True,
  "ACTIVATION": "leaky_relu"
}
print(json.dumps(p, indent=2))
')

  LOGFILE="$LOG_DIR/run_${MODEL}_T${T}.log"
  echo "============================"
  echo "Running model: $MODEL | T: $T"
  echo "Parameters:"
  echo "$PARAMS"
  echo "============================"
  python3 -u -m sourcedet.run_training --nwk "$NWK" --params "$PARAMS" --seed "$SEED" --run-name "${MODEL}_${NETWORK}_T${T}" \ 2>&1 | tee "$LOGFILE"
  echo "============================"
  echo "Done: $MODEL | T: $T"
  echo "============================"
done

echo "============================"
echo "All T range runs complete."