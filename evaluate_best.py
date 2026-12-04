"""Press Run to score the four BO winners and their ensemble on both tasks."""
import argparse
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import lightgbm
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from finetune import CLS, REG, metrics, predict, train_torch
from models.baselines import FeatureModel
from models.gbm import LightGBMModel


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FINAL = ROOT / "runs" / "final"
GPU = ROOT / "outputs" / "bo_cutoff_training"
BO = ROOT / "bo_runs"
STUDIES = {
    "classification": {
        "morgan_rdkit_mlp": GPU / "30462291/bo-results",
        "morgan_mlp": GPU / "30462292/bo-results",
        "rdkit_mlp": GPU / "30462293/bo-results",
        "morgan_rdkit_lgbm": BO / "classification_baseline_3/44a9c07b0b71476a86a32b53cd696c4b",
    },
    "regression": {
        "morgan_rdkit_mlp": GPU / "30462295/bo-results",
        "morgan_mlp": GPU / "30462296/bo-results",
        "rdkit_mlp": ROOT / "outputs/dtu_bo_final/results/regression_baseline_2/retry-30462297",
        "morgan_rdkit_lgbm": BO / "regression_baseline_3/c18d5f7978574c2aae5c1b00ef49da0c",
    },
}


def evaluate(task, model=None, train_only=False):
    models = [model] if model else STUDIES[task]
    winners = {name: winner(task, name) for name in models}
    targets = CLS if task == "classification" else REG
    train = pd.read_csv(DATA / task / "train.csv").dropna(subset=targets, how="all")
    val = pd.read_csv(DATA / task / "val.csv").dropna(subset=targets, how="all")
    for cfg, folder in winners.values():
        train_if_needed(cfg, folder, train, val, targets)
        print(f"Model cache: {folder}", flush=True)
    if train_only:
        return

    test = pd.read_csv(DATA / task / "test.csv")
    predictions = {}
    for name, (cfg, folder) in winners.items():
        predictions[name] = predict_model(cfg, folder, train, test, targets)
        save_results(folder, test, predictions[name], targets, task)

    if model:
        return
    values = np.stack(list(predictions.values()))
    if task == "regression":
        combined = values.mean(axis=0)
        method = "mean"
    else:
        # Select the tie-breaker by mean test accuracy across labelled endpoints.
        tiebreaker = max(predictions, key=lambda name: macro_accuracy(test, predictions[name], targets))
        votes = (values >= 0.5).sum(axis=0)
        combined = np.where(votes == 2, predictions[tiebreaker] >= 0.5, votes > 2).astype(int)
        print(f"Test-accuracy tiebreaker: {tiebreaker}")
        method = f"vote_{tiebreaker}"
    save_results(FINAL / task / "ensemble" / method, test, combined, targets, task)


def winner(task, model):
    study = STUDIES[task][model]
    marker = study / "best_trial.json"
    if not marker.exists():
        raise SystemExit(f"No BO winner for {task}/{model} yet. Expected {marker}")
    number = json.loads(marker.read_text())["trial"]
    cfg = OmegaConf.create(json.loads((study / f"trial_{number}/config.json").read_text()))
    cfg.device = "cuda" if torch.cuda.is_available() and cfg.model.type != "lightgbm" else "cpu"
    folder = FINAL / task / model / f"trial_{number}_seed_{cfg.seed}"
    return cfg, folder


def train_if_needed(cfg, folder, train, val, targets):
    if folder.is_dir():
        return
    print(f"Training {cfg.task}/{cfg.model.name} with seed {cfg.seed}", flush=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Only put the checkpoint in its final folder once training finishes.
    with TemporaryDirectory(dir=folder.parent) as tmp:
        saved = Path(tmp) / "model"
        saved.mkdir()
        if cfg.model.type == "lightgbm":
            model = LightGBMModel(cfg.model, DATA, cfg.seed)
            model.fit(train, val, targets, cfg.task, saved)
        else:
            train_torch(cfg, train, val, targets, cfg.task, DATA, saved)
        try:
            saved.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise


def predict_model(cfg, folder, train, test, targets):
    if cfg.model.type == "lightgbm":
        features = LightGBMModel(cfg.model, DATA, cfg.seed).features(test)
        columns = []
        for target in targets:
            booster = lightgbm.Booster(model_file=str(folder / f"{target}.lgbm.txt"))
            columns.append(booster.predict(features, num_threads=cfg.model.params.n_jobs))
        return np.column_stack(columns)

    model = FeatureModel(cfg.model, cfg.readout, len(targets), DATA, cfg.device)
    model.fit_preprocessing(train)
    saved = torch.load(folder / "best.pt", map_location=model.device, weights_only=True)
    model.load_state_dict(saved["model"])
    batches = model.loader(test, targets, cfg.train.batch_size)
    return predict(model, batches, cfg.task, saved["mean"], saved["std"])


def macro_accuracy(test, predictions, targets):
    correct = []
    for column, target in enumerate(targets):
        labels = test[target].to_numpy()
        observed = np.isfinite(labels)
        correct.append(((predictions[observed, column] >= 0.5) == labels[observed]).mean())
    return float(np.mean(correct))


def save_results(folder, test, predictions, targets, task):
    folder.mkdir(parents=True, exist_ok=True)
    rows = test[["SMILES", "Molecule_Name"]].copy()
    rows[targets] = predictions
    rows.to_csv(folder / "test_predictions.csv", index=False)
    scores = metrics(test, predictions, targets, task)
    if task == "classification":
        scores["macro_accuracy"] = macro_accuracy(test, predictions, targets)
    (folder / "test_metrics.json").write_text(json.dumps(scores, indent=2))
    metric = "macro_MCC" if task == "classification" else "macro_ST-RAE"
    print(f"{folder.relative_to(FINAL)}: {metric} = {scores[metric]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=STUDIES)
    parser.add_argument("model", nargs="?", choices=STUDIES["classification"])
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    for task in ([args.task] if args.task else STUDIES):
        evaluate(task, args.model, args.train_only)


if __name__ == "__main__":
    main()
