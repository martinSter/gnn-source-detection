#!/bin/bash

# -------- CONFIGURATION --------
LOG_DIR="run_logs"
NWK="nwk/iceland.yaml"

mkdir -p "$LOG_DIR"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
echo "Generated 64-bit seed: $SEED"

# -------- FIXED PARAMETERS --------
AGG="sum"
BN=true
BS=128
BETA=8.5
DROPOUT=0.05
EMB=16
FA=false
HC=64
LAYERS=6
LR=0.001
EPOCHS=500
NU=1.0
PAT=5
POST=1
PRE=1
SIMS=2000
SKIP=true

# -------- VARIABLE PARAMETER --------
#Ts=(0.25 0.5 0.75 1.0 1.25 1.5 1.75 2.0 2.25 2.5 2.75 3.0)
#Ts=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2)
Ts=(0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6)
#Ts=(0.02 0.04 0.06 0.08 0.10 0.12 0.14 0.16 0.18 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
#Ts=(0.02 0.20)

# -------- LOOP OVER Ts --------
COUNTER=0

for T in "${Ts[@]}"; do
  ((COUNTER++))
  LOGFILE="$LOG_DIR/run_$COUNTER.log"

  PARAMS=$(cat <<EOF
{
  "AGGREGATION": "$AGG",
  "BATCH_NORMALIZATION": $BN,
  "BATCH_SIZE": $BS,
  "BETA": $BETA,
  "DROPOUT_RATE": $DROPOUT,
  "EMBED_DIM_PREPROCESS": $EMB,
  "FEATURE_AUGMENTATION": $FA,
  "HIDDEN_CHANNELS": $HC,
  "LAYERS": $LAYERS,
  "LEARNING_RATE": $LR,
  "NEPOCHS": $EPOCHS,
  "NU": $NU,
  "PATIENCE": $PAT,
  "POSTPROCESSING_LAYERS": $POST,
  "PREPROCESSING_LAYERS": $PRE,
  "SIM_PER_SEED": $SIMS,
  "SKIP": $SKIP,
  "T": $T
}
EOF
)

  echo "🔁 Run $COUNTER (T=$T)..."
  echo "$PARAMS" > "$LOGFILE.params.json"

  python3 -u run_training.py --nwk "$NWK" --params "$(cat "$LOGFILE.params.json")" --seed "$SEED" 2>&1 | tee "$LOGFILE"
done

# -------- DONE --------
echo "✅ All runs complete. Logs saved in $LOG_DIR"