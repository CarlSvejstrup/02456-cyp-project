"""Run one Optuna trial. On the HPC keep every score and only the best model."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


class TrialRunner:
    def __init__(self, run_dir, task):
        self.run_dir = run_dir
        self.metric = "macro_MCC" if task == "classification" else "macro_ST-RAE"
        self.best_score = None
        self.best_files = []
        root = os.getenv("CYP_BO_RESULTS_DIR")
        self.archive = Path(root) / run_dir.name if root else None
        if self.archive:
            print(f"BO results: {self.archive}", flush=True)

    def run(self, args, number):
        trial = f"trial_{number}"
        if self.archive is None:
            score = self.train(args, self.run_dir / trial)
            if self.is_best(score):
                self.record_winner(self.run_dir, number, score)
            return score

        # Train in scratch space so thousands of checkpoints don't fill the HPC drive.
        with TemporaryDirectory(prefix="cyp-bo-") as tmp:
            output = Path(tmp) / trial
            score = self.train(args, output)

            saved = self.archive / trial
            saved.mkdir(parents=True)
            for name in ("config.json", "validation_metrics.json"):
                shutil.copy2(output / name, saved / name)

            if self.is_best(score):
                self.save_best(output, saved, number, score)
            return score

    def train(self, args, folder):
        command = [*args, f"hydra.run.dir={folder}"]
        # Keep successful HPC trials quiet. Show the training error if one fails.
        if self.archive:
            run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if run.returncode:
                lines = run.stdout.decode(errors="replace").splitlines()
                print("\n".join(lines[-30:]), flush=True)
                run.check_returncode()
        else:
            subprocess.run(command, check=True)
        scores = json.loads((folder / "validation_metrics.json").read_text(encoding="utf-8"))
        return scores[self.metric]

    def is_best(self, score):
        if score is None or not math.isfinite(score):
            return False
        if self.best_score is None:
            return True
        if self.metric == "macro_MCC":
            return score > self.best_score
        return score < self.best_score

    def save_best(self, output, saved, number, score):
        files = []
        for pattern in ("best.pt", "*.lgbm.txt", "best_iterations.json", "validation_predictions.csv"):
            for path in output.glob(pattern):
                shutil.copy2(path, saved / path.name)
                files.append(saved / path.name)

        # Update the winner before removing the old checkpoint. The watchdog reads this file.
        self.record_winner(self.archive, number, score)
        for path in self.best_files:
            path.unlink()
        self.best_files = files

    def record_winner(self, folder, number, score):
        marker = folder / ".best_trial.json.tmp"
        marker.write_text(json.dumps({"trial": number, "metric": self.metric, "value": score}), encoding="utf-8")
        marker.replace(folder / "best_trial.json")
        self.best_score = score
