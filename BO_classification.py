import optuna
import subprocess
import sys
from pathlib import Path
import json
from uuid import uuid4

if False:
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
    else: print(float(run.stdout.split("'macro_ST-RAE': ")[1][:-2]))

    quit()
task = "classification"

run_dir = Path("bo_runs") / uuid4().hex
# Define the objective function
def objective(trial):
    output_dir = run_dir / f"trial_{trial.number}"
    dropout = trial.suggest_float("dropout", 0, 0.5)
    hidden_dim = trial.suggest_int("hidden_dim", 64, 1024)
    num_layers = trial.suggest_int("num_layers", 1, 10)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
    encoder_lr = trial.suggest_float("encoder_lr", 1e-6, 1e-3, log=True)
    readout_lr = trial.suggest_float("readout_lr", 1e-5, 1e-2, log=True)

    run = subprocess.run(
        [
            sys.executable,
            "finetune.py",
            f"task={task}",
            "model=atom_jepa",
            "model.precision=bf16",
            "train.batch_size=32",
            f"readout.dropout={dropout}",
            f"readout.hidden_dim={hidden_dim}",
            f"readout.num_layers={num_layers}",
            f"train.weight_decay={weight_decay}",
            f"model.encoder_lr={encoder_lr}",
            f"model.readout_lr={readout_lr}",
            f"hydra.run.dir={output_dir}",
            f"model.freeze_encoder=true", 
            f"model.freeze_epochs=10",
            f"eval_test=false",
        ],
        check=False,
    )
    if run.returncode != 0:
        raise optuna.TrialPruned()
    with (output_dir / "validation_metrics.json").open() as f:
        metrics = json.load(f)
        if task == "classification":
            return metrics["macro_MCC"]
        else:
            return metrics["macro_ST-RAE"]
    if task == "classification": return float(run.stdout.split("'macro_MCC': ")[-1][:-2])
    return float(run.stdout.split("'macro_ST-RAE': ")[-1][:-2])

if task == "classification":
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(),
        study_name="BO_run_1"
    )

if task == "regression":
    study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(),
            study_name="BO_run_1"
    )

# Run for the job walltime (-W 24:00), with a margin for the last trial.
study.optimize(objective, timeout=23.5 * 60 * 60)

print("Best score:", study.best_value)
print("Best parameters:", study.best_params)