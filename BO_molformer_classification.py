import optuna
import subprocess
import sys
from pathlib import Path
import json
from uuid import uuid4

# Same as BO_classification.py, but for MoLFormer. Its encoder is frozen, so there is no
# encoder_lr, no freeze settings and no precision here: only the readout is tuned.
task = "classification"

run_dir = Path("bo_runs") / uuid4().hex
# Define the objective function
def objective(trial):
    output_dir = run_dir / f"trial_{trial.number}"
    dropout = trial.suggest_float("dropout", 0, 0.5)
    hidden_dim = trial.suggest_int("hidden_dim", 64, 1024)
    num_layers = trial.suggest_int("num_layers", 1, 10)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
    readout_lr = trial.suggest_float("readout_lr", 1e-5, 1e-2, log=True)

    run = subprocess.run(
        [
            sys.executable,
            "finetune.py",
            f"task={task}",
            "model=molformer",
            "train.batch_size=32",
            f"readout.dropout={dropout}",
            f"readout.hidden_dim={hidden_dim}",
            f"readout.num_layers={num_layers}",
            f"train.weight_decay={weight_decay}",
            f"model.readout_lr={readout_lr}",
            f"hydra.run.dir={output_dir}",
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

study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(),
        study_name="BO_molformer_classification",
)

# Run for the job walltime (-W 24:00), with a margin for the last trial.
study.optimize(objective, timeout=23.5 * 60 * 60)

print("Best score:", study.best_value)
print("Best parameters:", study.best_params)
