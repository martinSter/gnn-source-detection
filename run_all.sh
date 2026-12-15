#!/bin/bash
# Runs all experiments for one network: './run_all.sh karate'
# Runs only some of the experiments:    './run_all.sh karate comparison ablation'
#
# The results are stored in data/<NETWORK>/<EXPERIMENT>/. You can stop the script at any time
# and start it again: runs that have already been completed are skipped.

# -------- GENERAL CONFIGURATION --------
# Number of seeds for the comparison of all models and for all other experiments
N_SEEDS=10
N_SEEDS_OTHER=3
# Models in the comparison and model used for all other experiments
MODELS=(IGCN DONG SHAH HADDAD MLP MLPGLOBAL)
MAIN_MODEL="SHAH"
# Seed s is used for training (simulations, initial weights, batch order, and dropout). It is
# the same for all models, i.e., they are all trained on the same simulations. The test
# simulations use the seed TEST_SEED_OFFSET + s and are also the same for all models.
TEST_SEED_OFFSET=1000

# -------- CHECK ARGUMENTS --------
ALL_EXPERIMENTS=(comparison ablation detectability scaling sampled_T sigma)
if [ -z "$1" ]; then
  echo "Usage: ./run_all.sh <NETWORK> [EXPERIMENTS]"
  echo "Available networks: karate, iceland, dolphin, fraternity, workplace, highschool2013"
  echo "Available experiments: ${ALL_EXPERIMENTS[*]} (default: all of them)"
  exit 1
fi
NETWORK="$1"
shift
EXPERIMENTS=("$@")
if [ ${#EXPERIMENTS[@]} -eq 0 ]; then
  EXPERIMENTS=("${ALL_EXPERIMENTS[@]}")
fi
for EXPERIMENT in "${EXPERIMENTS[@]}"; do
  if [[ ! " ${ALL_EXPERIMENTS[*]} " == *" $EXPERIMENT "* ]]; then
    echo "Unknown experiment: $EXPERIMENT (available: ${ALL_EXPERIMENTS[*]})"
    exit 1
  fi
done

# -------- NETWORK-SPECIFIC PARAMETERS --------
case "$NETWORK" in
  karate)         BETA=1.3;   T=0.85 ;;
  iceland)        BETA=5.1;   T=0.34 ;;
  dolphin)        BETA=0.9;   T=2.2  ;;
  fraternity)     BETA=0.073; T=3.5  ;;
  workplace)      BETA=0.165; T=3.5  ;;
  highschool2013) BETA=0.065; T=7.5  ;;
  *) echo "No parameters for network: $NETWORK"; exit 1 ;;
esac

# -------- CHECK SIMULATOR --------
if [ ! -x sir/sir ]; then
  echo "The simulator has not been compiled yet. Run 'make -B -C sir' first."
  exit 1
fi

# Names of failed runs
FAILED=()
# Stop the entire script (and not just the current run) with Ctrl+C
trap 'echo "Stopped."; exit 130' INT TERM

# -------- STANDARD PARAMETERS --------
# Every KEY=VALUE pair that is provided replaces one of the standard parameters.
make_params() {
  python3 -c '
import json, sys
p = {
  "MODEL": sys.argv[1],
  "BATCH_SIZE": 128,
  "BETA": float(sys.argv[2]),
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
  "T": float(sys.argv[3]),
  "SAMPLED_T": False,
  "BATCH_NORMALIZATION": True,
  "SKIP": True,
  "ACTIVATION": "leaky_relu",
  "AGGREGATION": "max"
}
for pair in sys.argv[4:]:
  key, value = pair.split("=")
  if key not in p:
    sys.exit(f"Unknown parameter: {key}")
  # Keep the type of the standard parameter.
  p[key] = value == "true" if isinstance(p[key], bool) else type(p[key])(value)
print(json.dumps(p, indent=2))
' "$@"
}

# -------- TRAINING AND INFERENCE --------
# Usage: run <EXPERIMENT> <SETTING> <MODEL> <SEED> <METHODS> [KEY=VALUE ...]
run() {
  local EXPERIMENT="$1" SETTING="$2" MODEL="$3" SEED="$4" METHODS="$5"
  shift 5
  local NAME="${SETTING}_seed${SEED}"
  local BASE="data/$NETWORK/$EXPERIMENT"
  local LOG="run_logs/$NETWORK/${EXPERIMENT}_${NAME}"
  local PARAMS DIR
  mkdir -p "$BASE" "run_logs/$NETWORK"

  echo "============================"
  echo "$(date '+%Y-%m-%d %H:%M:%S') | $NETWORK | $EXPERIMENT | $NAME"

  # Is there already a completed training run? Incomplete runs are moved to data/<NETWORK>/failed.
  local DONE=""
  for DIR in "$BASE/${NAME}"_[0-9]*/; do
    [ -d "$DIR" ] || continue
    if [ -f "${DIR}training_summary.yaml" ]; then
      DONE="${DIR%/}"
    else
      mkdir -p "data/$NETWORK/failed"
      mv "${DIR%/}" "data/$NETWORK/failed/"
    fi
  done

  # Training
  if [ -n "$DONE" ]; then
    echo "Training already completed."
  else
    if ! PARAMS=$(make_params "$MODEL" "$BETA" "$T" "$@"); then
      FAILED+=("$EXPERIMENT/$NAME (parameters)")
      return
    fi
    if ! python3 -u -m sourcedet.run_training --nwk "nwk/$NETWORK.yaml" --params "$PARAMS" --seed "$SEED" --run-name "$NETWORK/$EXPERIMENT/$NAME" > "${LOG}_training.log" 2>&1; then
      echo "Training FAILED, see ${LOG}_training.log"
      FAILED+=("$EXPERIMENT/$NAME (training)")
      return
    fi
    for DIR in "$BASE/${NAME}"_[0-9]*/; do DONE="${DIR%/}"; done
    grep -E "^Saving model" "${LOG}_training.log"
  fi

  # Inference
  if [ -f "$DONE/inference/settings.yaml" ]; then
    echo "Inference already completed."
    return
  fi
  if [ -d "$DONE/inference" ]; then
    mkdir -p "data/$NETWORK/failed"
    mv "$DONE/inference" "data/$NETWORK/failed/$(basename "$DONE")_inference_$(date +%s)"
  fi
  if ! python3 -u -m sourcedet.run_inference "${DONE#data/}" --methods "$METHODS" --test-seed $((TEST_SEED_OFFSET + SEED)) > "${LOG}_inference.log" 2>&1; then
    echo "Inference FAILED, see ${LOG}_inference.log"
    FAILED+=("$EXPERIMENT/$NAME (inference)")
    return
  fi
  echo "Done."
}

# -------- EXPERIMENTS --------
# NOTE: The runs of MAIN_MODEL in the comparison also serve as the standard setting in all other
# experiments (T, 500 simulations, sigma = 0, and the baseline of the ablation study). That is why
# the standard setting does not show up again below.

# Comparison of all models and benchmarks
# The benchmarks are the same for all models (same simulations), so we only run them once per seed.
run_comparison() {
  for SEED in $(seq 1 $N_SEEDS); do
    for MODEL in "${MODELS[@]}"; do
      METHODS="GNN"
      if [ "$MODEL" = "$MAIN_MODEL" ]; then
        METHODS="GNN,RANDOM,JORDAN,BETWEENNESS,SME,MCS"
      fi
      run comparison "$MODEL" "$MODEL" "$SEED" "$METHODS"
    done
  done
}

# Ablation study
run_ablation() {
  for SEED in $(seq 1 $N_SEEDS_OTHER); do
    run ablation no_batchnorm "$MAIN_MODEL" "$SEED" GNN BATCH_NORMALIZATION=false
    run ablation no_skip "$MAIN_MODEL" "$SEED" GNN SKIP=false
    for VALUE in 0.0 0.2 0.3; do
      run ablation "dropout_$VALUE" "$MAIN_MODEL" "$SEED" GNN DROPOUT_RATE=$VALUE
    done
    for VALUE in 2 4 6 8 10; do
      run ablation "layers_$VALUE" "$MAIN_MODEL" "$SEED" GNN LAYERS=$VALUE
    done
    for VALUE in 32 64 128 256; do
      run ablation "hidden_$VALUE" "$MAIN_MODEL" "$SEED" GNN HIDDEN_CHANNELS=$VALUE
    done
    for VALUE in relu prelu; do
      run ablation "activation_$VALUE" "$MAIN_MODEL" "$SEED" GNN ACTIVATION=$VALUE
    done
  done
}

# Detectability over time: T/4, 2T/4, ..., 16T/4 (4T/4 is the standard setting)
run_detectability() {
  for SEED in $(seq 1 $N_SEEDS_OTHER); do
    for K in 1 2 3 5 6 7 8 9 10 11 12 13 14 15 16; do
      VALUE=$(python3 -c "print(round($K * $T / 4, 6))")
      run detectability "T_$VALUE" "$MAIN_MODEL" "$SEED" GNN,RANDOM,JORDAN,BETWEENNESS,SME,MCS T=$VALUE
    done
  done
}

# Number of training simulations per node (SME and MCS depend on them as well)
run_scaling() {
  for SEED in $(seq 1 $N_SEEDS_OTHER); do
    for VALUE in 50 5000 10000; do
      run scaling "sims_$VALUE" "$MAIN_MODEL" "$SEED" GNN,SME,MCS SIM_PER_SEED=$VALUE
    done
  done
}

# Uncertainty about the duration T during training: T is sampled uniformly between 0 and 4T
# (SME and MCS depend on it as well). The test simulations still use the fixed T.
run_sampled_T() {
  for SEED in $(seq 1 $N_SEEDS_OTHER); do
    run sampled_T sampled_T "$MAIN_MODEL" "$SEED" GNN,SME,MCS SAMPLED_T=true
  done
}

# Uncertainty about the infection rate during training (SME and MCS depend on it as well)
run_sigma() {
  for SEED in $(seq 1 $N_SEEDS_OTHER); do
    for VALUE in 0.25 0.5 0.75; do
      run sigma "sigma_$VALUE" "$MAIN_MODEL" "$SEED" GNN,SME,MCS SIGMA=$VALUE
    done
  done
}

# -------- RUN --------
for EXPERIMENT in "${EXPERIMENTS[@]}"; do
  "run_$EXPERIMENT"
done

echo "============================"
if [ ${#FAILED[@]} -eq 0 ]; then
  echo "$(date '+%Y-%m-%d %H:%M:%S') | All runs completed for $NETWORK."
else
  echo "${#FAILED[@]} run(s) failed for $NETWORK (start the script again to repeat only these):"
  printf '  %s\n' "${FAILED[@]}"
  exit 1
fi
