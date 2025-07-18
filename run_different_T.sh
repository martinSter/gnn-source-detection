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
DROPOUT=0.2
EMB=64
FA=false
HC=64
LAYERS=5
LR=0.001
EPOCHS=500
NU=1.0
PAT=5
POST=0
PRE=0
SIMS=100
SKIP=true

# -------- VARIABLE PARAMETER --------
Ts=(0.02 0.04 0.06 0.08 0.10 0.12 0.14 0.16 0.18 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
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