import optuna
import subprocess
import sys
from pathlib import Path
import json
from uuid import uuid4


task = "classification"

run_dir = Path("bo_runs") / uuid4().hex
# Define the objective function
def objective(trial):
    output_dir = run_dir / f"trial_{trial.number}"
    learning_rate = trial.suggest_float("learning_rate", 0.005, 0.1, log=True)
    num_leaves = trial.suggest_int("num_leaves", 8, 64)
    min_child_samples = trial.suggest_int("min_child_samples", 5, 100)
    reg_lambda = trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True)

    subprocess.run(
        [
            sys.executable,
            "finetune.py",
            f"task={task}",
            "model=morgan_rdkit_lgbm",
            f"model.params.learning_rate={learning_rate}",
            f"model.params.num_leaves={num_leaves}",
            f"model.params.min_child_samples={min_child_samples}",
            f"model.params.reg_lambda={reg_lambda}",
            f"hydra.run.dir={output_dir}",
            "eval_test=false",
        ],
        check=True,
    )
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

study.optimize(objective, n_trials=5000)

print("Best score:", study.best_value)
print("Best parameters:", study.best_params)