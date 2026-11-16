import optuna
import subprocess
import sys
from pathlib import Path

if True:
    trial_number = 1
    task = "classification"
    output_dir = Path("bo_runs") / f"trial_{trial_number}"

    run = subprocess.run(
        [
            sys.executable,
            "finetune.py",
            f"task={task}",
            "model=atom_jepa",
            "train.epochs=1",
            f"readout.num_layers={1}",

            f"hydra.run.dir={output_dir}",
        ],
        capture_output=True,
        text=True,

        check=True,
    )
    if task == "classification": print(float(run.stdout.split("'macro_MCC': ")[1][:-2]))
    print(float(run.stdout.split("'macro_ST-RAE': ")[1][:-2]))

quit()

# Define the objective function
def objective(trial, task):
    output_dir = Path("bo_runs") / f"trial_{trial_number}"
    dropout = trial.suggest_float(dropout, 0, 1)
    hidden_dim = trial.suggest_int("hidden_dim", 64, 1024)
    num_layers = trial.suggest_int("num_layers", 1, 10)
    weight_decay = 1**-trial.suggest_float("weight_decay", 1, 10)
    encoder_lr = 1**-trial.suggest_float("encoder_lr", 0, 6)
    readout_lr = 1**-trial.readout_lr("weight_decay", 0, 6)


    task = task

    run = subprocess.run(
        [
            sys.executable,
            "finetune.py",
            f"task={task}",
            "model=morgan_mlp",
            f"readout.dropout={dropout}",
            f"readout.hidden_dim={hidden_dim}",
            f"readout.num_layers={num_layers}",
            f"train.weight_decay={weight_decay}",
            f"train.encoder_lr={encoder_lr}",
            f"train.readout_lr={readout_lr}",
            f"hydra.run.dir={output_dir}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    if task == "classification": return float(run.stdout.split("'macro_MCC': ")[-1][:-2])
    return float(run.stdout.split("'macro_ST-RAE': ")[-1][:-2])


# Create a study and optimize
study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(),
    study_name="BO_run_1"
)

study.optimize(objective, n_trials=50)

print("Best score:", study.best_value)
print("Best parameters:", study.best_params)