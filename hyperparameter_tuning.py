import json
import subprocess
import optuna
import tempfile

# Path to your training script and network YAML file
PYTHON_SCRIPT = "run_training.py"
NWK = "nwk/iceland.yaml"

# How many runs?
NTRIALS = 3

# Objective function to optimize.
# The function will return the final validation set loss.
def objective(trial):
    # Define the hyperparameter search space.
    # IMPORTANT: we can also fix the hyperparameters, e.g., with "AGGREGATION": "sum".
    params = {
        "AGGREGATION": "sum",
        "BATCH_NORMALIZATION": True,
        "BATCH_SIZE": trial.suggest_categorical("BATCH_SIZE", [16, 32, 64, 128]),
        "BETA": 8.0,
        "DROPOUT_RATE": trial.suggest_categorical("DROPOUT_RATE", [0.0, 0.2, 0.4]),
        "EMBED_DIM_PREPROCESS": trial.suggest_categorical("EMBED_DIM_PREPROCESS", [16, 32, 64]),
        "FEATURE_AUGMENTATION": False,
        "HIDDEN_CHANNELS": trial.suggest_categorical("HIDDEN_CHANNELS", [16, 32, 64]),
        "LAYERS": trial.suggest_categorical("LAYERS", [2, 3, 4, 5, 6]),
        "LEARNING_RATE": 0.001,
        "NEPOCHS": 500,
        "NU": 1.0,
        "PATIENCE": 5,
        "POSTPROCESSING_LAYERS": trial.suggest_categorical("POSTPROCESSING_LAYERS", [0, 1, 2]),
        "PREPROCESSING_LAYERS": trial.suggest_categorical("PREPROCESSING_LAYERS", [0, 1, 2]),
        "SIM_PER_SEED": 200,
        "SKIP": trial.suggest_categorical("SKIP", [True, False]),
        "T": 0.2,
    }

    # Save params temporarily as JSON
    with tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.json') as f:
        json.dump(params, f)
        f.flush()

        # Call the training script
        result = subprocess.run(
            ["python3", PYTHON_SCRIPT, "--nwk", NWK, "--params", json.dumps(params)],
            capture_output=True,
            text=True
        )

    # Return the standard output.
    print(result.stdout)

    # A numeric value must be returned for Optuna's optimization.
    # We use the validation set loss.
    try:
        for line in result.stdout.splitlines():
            if "VAL_LOSS:" in line:
                val_loss = float(line.split("VAL_LOSS:")[1].strip())
                return val_loss
    except Exception as e:
        print(f"⚠️ Failed to extract validation loss: {e}")
    # Penalize if the script fails or doesn't return a metric.
    return float('inf')

# Run the optimization.
if __name__ == "__main__":
    # Initialize the optimizer (loss should be minimized).
    study = optuna.create_study(direction="minimize")
    # Optimize.
    study.optimize(objective, n_trials=NTRIALS)
    # Print best combination.
    print("Best trial:")
    print(study.best_trial)
