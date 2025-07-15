import json
import subprocess
import optuna
import tempfile

# Path to your training script and network YAML file
PYTHON_SCRIPT = "run_training.py"
NWK = "nwk/karate.yaml"

# How many runs?
NTRIALS = 100

# Objective function to optimize.
# The function will return the final validation set loss.
def objective(trial):
    # Define the hyperparameter search space.
    # IMPORTANT: we can also fix the hyperparameters, e.g., with "AGGREGATION": "sum".
    params = {
        "AGGREGATION": "sum",
        "BATCH_NORMALIZATION": True,
        "BATCH_SIZE": trial.suggest_categorical("BATCH_SIZE", [16, 32, 64, 128]),
        "BETA": 1.4, # Iceland: 8.5 | Karate: 1.4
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
        "T": 0.75, # Iceland: 0.2 | Karate: 0.75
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
    
    # Empty list
    losses = []
    
    try:
        # Empty list
        losses = []
        for line in result.stdout.splitlines():
            if "Val. Loss:" in line:
                try:
                    loss = float(line.split("Val. Loss:")[1].strip())
                    losses.append(loss)
                except ValueError as ve:
                    print(f"⚠️ Could not parse loss from line: {line} — {ve}")
        if losses:
            recent_losses = losses[-5:]  # Take the last 5 losses
            avg_loss = sum(recent_losses) / len(recent_losses)
            return avg_loss
    except Exception as e:
        print(f"⚠️ Failed to extract validation losses: {e}")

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
