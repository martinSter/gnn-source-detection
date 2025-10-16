#!/bin/bash

# -------- CONFIGURATION --------
LOG_DIR="run_logs"
NWK="nwk/karate.yaml"

mkdir -p "$LOG_DIR"

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
echo "Generated 64-bit seed: $SEED"

# -------- PARAMETER SPACE --------
AGGREGATIONs=("sum")
BATCH_NORMALIZATIONs=(true)
BATCH_SIZEs=(128)
BETAs=(1.3)
DROPOUT_RATEs=(0.0 0.1 0.2 0.3)
EMBED_DIM_PREPROCESSs=(16)
FEATURE_AUGMENTATIONs=(false)
#HIDDEN_CHANNELSs=(16 32 64)
HIDDEN_CHANNELSs=(64)
#LAYERSs=(2 3 4 5 6 7 8)
LAYERSs=(2)
LEARNING_RATEs=(0.001)
NEPOCHSs=(500)
NUs=(1.0)
PATIENCEs=(5)
POSTPROCESSING_LAYERSs=(0)
PREPROCESSING_LAYERSs=(0)
SIM_PER_SEEDs=(500)
SKIPs=(true)
Ts=(0.85)

# -------- GRID SEARCH LOOP --------
COUNTER=0
for AGG in "${AGGREGATIONs[@]}"; do
for BN in "${BATCH_NORMALIZATIONs[@]}"; do
for BS in "${BATCH_SIZEs[@]}"; do
for BETA in "${BETAs[@]}"; do
for DROPOUT in "${DROPOUT_RATEs[@]}"; do
for EMB in "${EMBED_DIM_PREPROCESSs[@]}"; do
for FA in "${FEATURE_AUGMENTATIONs[@]}"; do
for HC in "${HIDDEN_CHANNELSs[@]}"; do
for LAYERS in "${LAYERSs[@]}"; do
for LR in "${LEARNING_RATEs[@]}"; do
for EPOCHS in "${NEPOCHSs[@]}"; do
for NU in "${NUs[@]}"; do
for PAT in "${PATIENCEs[@]}"; do
for POST in "${POSTPROCESSING_LAYERSs[@]}"; do
for PRE in "${PREPROCESSING_LAYERSs[@]}"; do
for SIMS in "${SIM_PER_SEEDs[@]}"; do
for SKIP in "${SKIPs[@]}"; do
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

  echo "🔁 Run $COUNTER..."
  echo "$PARAMS" > "$LOGFILE.params.json"

  python3 -u run_training.py --nwk "$NWK" --params "$(cat "$LOGFILE.params.json")" --seed "$SEED" 2>&1 | tee "$LOGFILE"

done; done; done; done; done; done; done; done; done;
done; done; done; done; done; done; done; done; done

# -------- DONE --------
echo "✅ All runs complete. Logs saved in $LOG_DIR"
