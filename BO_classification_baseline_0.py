import optuna
import sys
from pathlib import Path
from uuid import uuid4

from bo_trial import TrialRunner


task = "classification"

run_dir = Path("bo_runs") / uuid4().hex
runner = TrialRunner(run_dir, task)
# Define the objective function
def objective(trial):
    dropout = trial.suggest_float("dropout", 0, 0.5)
    hidden_dim = trial.suggest_int("hidden_dim", 64, 1024)
    num_layers = trial.suggest_int("num_layers", 1, 10)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
    readout_lr = trial.suggest_float("readout_lr", 1e-5, 1e-2, log=True)

    return runner.run(
        [
            sys.executable,
            "finetune.py",
            f"task={task}",
            "model=morgan_rdkit_mlp",
            f"readout.dropout={dropout}",
            f"readout.hidden_dim={hidden_dim}",
            f"readout.num_layers={num_layers}",
            f"train.weight_decay={weight_decay}",
            f"model.readout_lr={readout_lr}",
            f"eval_test=false",
        ],
        trial.number,
    )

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

study.optimize(objective, n_trials=5000)

print("Best score:", study.best_value)
print("Best parameters:", study.best_params)
