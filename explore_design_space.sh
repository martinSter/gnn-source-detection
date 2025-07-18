#!/bin/bash
# Run with ./explore_design_space.sh

# -------- GENERATE SEED --------
SEED=$(od -An -N8 -tu8 < /dev/urandom | tr -d ' ')
echo "Generated 64-bit seed: $SEED"

# Here we declare the possible values of both hyperparameters of the mode
# and parameters of the epidemic spread, i.e., how the epidemics are simulated.
declare -a AGGREGATIONs=("sum")
declare -a BATCH_NORMALIZATIONs=("true")
declare -a BATCH_SIZEs=("32" "64" "128")
declare -a BETAs=("8")
declare -a DROPOUT_RATEs=("0.0")
declare -a EMBED_DIM_PREPROCESSs=("16")
declare -a FEATURE_AUGMENTATIONs=("false")
declare -a HIDDEN_CHANNELSs=("16" "32" "64")
declare -a LAYERSs=("2" "4" "6")
declare -a LEARNING_RATEs=("0.001")
declare -a NEPOCHSs=("500")
declare -a NUs=("1.0")
declare -a PATIENCEs=("5")
declare -a POSTPROCESSING_LAYERSs=("0" "1" "2")
declare -a PREPROCESSING_LAYERSs=("0" "1" "2")
declare -a SIM_PER_SEEDs=("200")
declare -a SKIPs=("true")
declare -a Ts=("0.2")

# Here we define the file in which the network config is defined.
NWK="nwk/iceland.yaml"

# Number of experiments
NUM_RUNS=1

# Name of directory for log files
LOG_DIR="run_logs"
# Make the directory for log files
mkdir -p "$LOG_DIR"

# Run experiments and each time sample random values from grid.
for ((i = 1; i <= NUM_RUNS; i++)); do
  AGGREGATION=${AGGREGATIONs[$RANDOM % ${#AGGREGATIONs[@]}]}
  BATCH_NORMALIZATION=${BATCH_NORMALIZATIONs[$RANDOM % ${#BATCH_NORMALIZATIONs[@]}]}
  BATCH_SIZE=${BATCH_SIZEs[$RANDOM % ${#BATCH_SIZEs[@]}]}
  BETA=${BETAs[$RANDOM % ${#BETAs[@]}]}
  DROPOUT_RATE=${DROPOUT_RATEs[$RANDOM % ${#DROPOUT_RATEs[@]}]}
  EMBED_DIM_PREPROCESS=${EMBED_DIM_PREPROCESSs[$RANDOM % ${#EMBED_DIM_PREPROCESSs[@]}]}
  FEATURE_AUGMENTATION=${FEATURE_AUGMENTATIONs[$RANDOM % ${#FEATURE_AUGMENTATIONs[@]}]}
  HIDDEN_CHANNELS=${HIDDEN_CHANNELSs[$RANDOM % ${#HIDDEN_CHANNELSs[@]}]}
  LAYERS=${LAYERSs[$RANDOM % ${#LAYERSs[@]}]}
  LEARNING_RATE=${LEARNING_RATEs[$RANDOM % ${#LEARNING_RATEs[@]}]}
  NEPOCHS=${NEPOCHSs[$RANDOM % ${#NEPOCHSs[@]}]}
  NU=${NUs[$RANDOM % ${#NUs[@]}]}
  PATIENCE=${PATIENCEs[$RANDOM % ${#PATIENCEs[@]}]}
  POSTPROCESSING_LAYERS=${POSTPROCESSING_LAYERSs[$RANDOM % ${#POSTPROCESSING_LAYERSs[@]}]}
  PREPROCESSING_LAYERS=${PREPROCESSING_LAYERSs[$RANDOM % ${#PREPROCESSING_LAYERSs[@]}]}
  SIM_PER_SEED=${SIM_PER_SEEDs[$RANDOM % ${#SIM_PER_SEEDs[@]}]}
  SKIP=${SKIPs[$RANDOM % ${#SKIPs[@]}]}
  T=${Ts[$RANDOM % ${#Ts[@]}]}

  # Build JSON string
  PARAMS="{\"AGGREGATION\": \"$AGGREGATION\", \"BATCH_NORMALIZATION\": $BATCH_NORMALIZATION, \"BATCH_SIZE\": $BATCH_SIZE, \"BETA\": $BETA, \"DROPOUT_RATE\": $DROPOUT_RATE, \"EMBED_DIM_PREPROCESS\": $EMBED_DIM_PREPROCESS, \"FEATURE_AUGMENTATION\": $FEATURE_AUGMENTATION, \"HIDDEN_CHANNELS\": $HIDDEN_CHANNELS, \"LAYERS\": $LAYERS, \"LEARNING_RATE\": $LEARNING_RATE, \"NEPOCHS\": $NEPOCHS, \"NU\": $NU, \"PATIENCE\": $PATIENCE, \"POSTPROCESSING_LAYERS\": $POSTPROCESSING_LAYERS, \"PREPROCESSING_LAYERS\": $PREPROCESSING_LAYERS, \"SIM_PER_SEED\": $SIM_PER_SEED, \"SKIP\": $SKIP, \"T\": $T}"

  echo "🔁 Run $i:"
  echo "Params: $PARAMS"
  
  # Create the log file
  LOGFILE="$LOG_DIR/run_$i.log"

  # Run Python script
  python3 run_training.py --nwk "$NWK" --params "$PARAMS" --seed "$SEED" 2>&1 | tee "$LOGFILE"

  echo "-----------------------------"
done
