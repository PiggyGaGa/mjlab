"""Train a masked offline execution-risk/tracking baseline; no runtime gate."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from rsl_rl.modules import CNN
from run_matched_execution_outcomes import ROOT, audit_bundle
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from mjlab.rl.spatial_softmax import SpatialSoftmaxCNN
from mjlab.tasks.depth_vision.risk import (
  EXECUTION_RISK_MODEL_TYPE,
  EXECUTION_RISK_MODEL_VERSION,
  INPUT_ABLATIONS,
  PREDICTOR_KEYS,
  ExecutionRiskDataset,
  ExecutionRiskModel,
  execution_risk_loss,
  file_sha256,
  risk_metrics,
)

TARGET_KEYS = (
  "risk_labels",
  "risk_mask",
  "tracking_mask",
  "candidate_tracking_mae",
  "nominal_tracking_mae",
)


def run_epoch(model, loader, device, optimizer=None):
  training = optimizer is not None
  model.train(training)
  predicted: dict[str, list[torch.Tensor]] = {"risk_logits": [], "tracking_mae": []}
  targets: dict[str, list[torch.Tensor]] = {k: [] for k in TARGET_KEYS}
  context = torch.enable_grad if training else torch.no_grad
  with context():
    for raw in loader:
      batch = {k: v.to(device, non_blocking=True) for k, v in raw.items()}
      result = model(*(batch[k] for k in PREDICTOR_KEYS))
      if not all(torch.isfinite(v).all() for v in result.values()):
        raise RuntimeError("Nonfinite execution-risk prediction")
      losses = execution_risk_loss(result, batch)
      if not torch.isfinite(losses["loss"]):
        raise RuntimeError("Nonfinite execution-risk loss")
      if optimizer is not None and (
        batch["risk_mask"].any() or batch["tracking_mask"].any()
      ):
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
      for k in predicted:
        predicted[k].append(result[k].detach().cpu())
      for k in targets:
        targets[k].append(raw[k].detach().cpu())
  predictions = {k: torch.cat(v) for k, v in predicted.items()}
  truth = {k: torch.cat(v) for k, v in targets.items()}
  return risk_metrics(predictions, truth), predictions, truth


def episode_metrics(dataset, predictions, targets):
  return {
    row["id"]: risk_metrics(
      {k: v[row["start"] : row["end"]] for k, v in predictions.items()},
      {k: v[row["start"] : row["end"]] for k, v in targets.items()},
    )
    for row in dataset.records
  }


def train_constants(dataset):
  masks = torch.cat([b["risk_mask"] for b in dataset.episodes])
  labels = torch.cat([b["risk_labels"] for b in dataset.episodes])
  prior = ((labels == 1) & masks).sum(0).double() / masks.sum(0)
  if not ((prior > 0) & (prior < 1)).all():
    raise ValueError("Training risk channels need both positive and negative exposure")
  complete = torch.cat([b["tracking_mask"] for b in dataset.episodes])
  truth = torch.cat(
    [
      torch.stack((b["candidate_tracking_mae"], b["nominal_tracking_mae"]), 1)
      for b in dataset.episodes
    ]
  )
  return {"risk_probability": prior.float(), "tracking_mae": truth[complete].mean(0)}


def constant_report(constants, dataset):
  targets = {k: torch.cat([b[k] for b in dataset.episodes]) for k in TARGET_KEYS}
  predicted = {
    "risk_logits": constants["risk_probability"].logit().expand(len(dataset), 2),
    "tracking_mae": constants["tracking_mae"].expand(len(dataset), 2, 3),
  }
  return {
    "combined": risk_metrics(predicted, targets),
    "episodes": episode_metrics(dataset, predicted, targets),
  }


def save_checkpoint(path, model, optimizer, epoch, config, validation):
  temporary = path.with_suffix(".pt.tmp")
  torch.save(
    {
      "model_type": EXECUTION_RISK_MODEL_TYPE,
      "model_version": EXECUTION_RISK_MODEL_VERSION,
      "model_config": model.model_config,
      "model": model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "epoch": epoch,
      "training_config": config,
      "selection_metric": "validation_masked_risk_nll",
      "validation": validation,
    },
    temporary,
  )
  temporary.replace(path)


def save_predictions(path, epoch, dataset, predictions, targets):
  temporary = path.with_suffix(".pt.tmp")
  torch.save(
    {
      "model_type": EXECUTION_RISK_MODEL_TYPE,
      "model_version": EXECUTION_RISK_MODEL_VERSION,
      "epoch": epoch,
      "records": dataset.records,
      "predictions": predictions,
      "risk_probability": predictions["risk_logits"].sigmoid(),
      "targets": targets,
      "metrics": risk_metrics(predictions, targets),
      "episodes": episode_metrics(dataset, predictions, targets),
    },
    temporary,
  )
  temporary.replace(path)
  path.with_suffix(".json").write_text(
    json.dumps(
      {
        "epoch": epoch,
        "combined": risk_metrics(predictions, targets),
        "episodes": episode_metrics(dataset, predictions, targets),
        "records": dataset.records,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )


def prepare_data(bundle, output):
  audit = audit_bundle(bundle, write_results=False)
  (output / "preflight.json").write_text(json.dumps(audit, indent=2) + "\n")
  if not audit["baseline_data_ready"]:
    raise ValueError("Matched bundle failed fresh integrity/pairing/coverage preflight")
  train = ExecutionRiskDataset(bundle, "train")
  validation = ExecutionRiskDataset(bundle, "validation")
  if (
    train.camera_shape != validation.camera_shape
    or train.proprio_dim != validation.proprio_dim
  ):
    raise ValueError("Train/validation predictor layouts differ")
  return train, validation, audit


def train(args, output, status):
  random.seed(args.seed)
  torch.manual_seed(args.seed)
  train_data, val_data, audit = prepare_data(args.bundle.resolve(), output)
  collection_plan = json.loads((args.bundle / "plan.json").read_text())
  shutil.copyfile(args.bundle / "plan.json", output / "collection-plan.json")
  shutil.copyfile(args.bundle / "audit.json", output / "collection-audit.json")
  sources = {}
  for name, path in {
    "trainer": Path(__file__),
    "model": Path(inspect.getfile(ExecutionRiskModel)),
    "audit": Path(inspect.getfile(audit_bundle)),
    "encoder": Path(inspect.getfile(SpatialSoftmaxCNN)),
    "cnn_backend": Path(inspect.getfile(CNN)),
  }.items():
    shutil.copyfile(path, output / f"{name}-source.py")
    sources[name] = file_sha256(path)
  model_config: dict[str, Any] = {
    "history_length": train_data.camera_shape[0],
    "proprio_dim": train_data.proprio_dim,
    "image_shape": list(train_data.camera_shape[-2:]),
  }
  input_ablation = args.input_ablation
  if input_ablation != "full":
    model_config["input_ablation"] = input_ablation
  config: dict[str, Any] = {
    "model_type": EXECUTION_RISK_MODEL_TYPE,
    "model_version": EXECUTION_RISK_MODEL_VERSION,
    "model_config": model_config,
    "input_ablation": input_ablation,
    "bundle": str(args.bundle.resolve()),
    "plan_sha256": file_sha256(args.bundle / "plan.json"),
    "locomotion_checkpoint": {
      "path": collection_plan.get("checkpoint"),
      "sha256": collection_plan.get("checkpoint_sha256"),
    },
    "submitted_audit_sha256": file_sha256(args.bundle / "audit.json"),
    "records": {"train": train_data.records, "validation": val_data.records},
    "samples": {
      "train": len(train_data),
      "validation": len(val_data),
      "optimized_train": len(train_data.supervised_indices),
    },
    "seed": args.seed,
    "epochs": args.epochs,
    "batch_size": args.batch_size,
    "learning_rate": args.learning_rate,
    "weight_decay": args.weight_decay,
    "device": args.device,
    "torch_version": str(torch.__version__),
    "source_sha256": sources,
    "loss": "plain masked BCE + masked Smooth-L1, equal weights; no class reweighting",
    "normalization": "supervised train proprioception+commands only; population std floor 1e-3",
    "training_sampler": "uniform shuffle of train samples with any valid supervision; no episode splitting",
    "selection": "minimum validation masked risk NLL; first epoch wins exact ties",
    "diagnostic_threshold": 0.5,
    "risk_channels": ["collision", "instability"],
    "tracking_order": ["candidate", "nominal"],
    "axis_units": ["m/s", "m/s", "rad/s"],
    "horizon_s": 1.0,
    "step_dt": 0.02,
    "data_totals": audit["totals"],
    "scope": "offline prediction baseline; no calibrated safety, runtime gate or held-out test inference",
  }
  (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
  if args.preflight_only:
    return "preflight_complete"
  device = torch.device(args.device)
  if device.type == "cuda":
    if not torch.cuda.is_available():
      raise RuntimeError("CUDA unavailable; use --preflight-only --device cpu to audit")
    torch.cuda.manual_seed_all(args.seed)
  model = ExecutionRiskModel(**model_config)
  model.fit_normalization(train_data.normalization_inputs())
  model.to(device)
  optimizer = AdamW(
    model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
  )
  train_loader = DataLoader(
    Subset(train_data, train_data.supervised_indices),
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=device.type == "cuda",
  )
  val_loader = DataLoader(
    val_data,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    pin_memory=device.type == "cuda",
  )
  constants = train_constants(train_data)
  (output / "constant-baseline.json").write_text(
    json.dumps(
      {
        "fit_on": "train only",
        "risk_prior": constants["risk_probability"].tolist(),
        "tracking_mean": constants["tracking_mae"].tolist(),
        "train": constant_report(constants, train_data),
        "validation": constant_report(constants, val_data),
      },
      indent=2,
    )
    + "\n"
  )
  best = math.inf
  history = []
  status.update(status="training", formal_training_started=True, completed_epochs=0)
  (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
  for epoch in range(1, args.epochs + 1):
    train_metrics, _, _ = run_epoch(model, train_loader, device, optimizer)
    val_metrics, predictions, targets = run_epoch(model, val_loader, device)
    nll = val_metrics["risk_nll"]
    if nll is None or not math.isfinite(nll):
      raise RuntimeError("Validation risk NLL is undefined/nonfinite")
    record = {"epoch": epoch, "train": train_metrics, "validation": val_metrics}
    history.append(record)
    (output / "metrics.json").write_text(
      json.dumps(history, indent=2, allow_nan=False) + "\n"
    )
    save_checkpoint(output / "last.pt", model, optimizer, epoch, config, val_metrics)
    save_predictions(
      output / "validation-last.pt", epoch, val_data, predictions, targets
    )
    if nll < best:
      best = nll
      save_checkpoint(output / "best.pt", model, optimizer, epoch, config, val_metrics)
      save_predictions(
        output / "validation-best.pt", epoch, val_data, predictions, targets
      )
    status.update(completed_epochs=epoch, last_validation_risk_nll=nll)
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(
      f"epoch={epoch}/{args.epochs} train_risk_nll={train_metrics['risk_nll']:.5f} val_risk_nll={nll:.5f} "
      f"val_misses={[r['misses'] for r in val_metrics['risk']]}",
      flush=True,
    )
  train_data.verify_unchanged()
  val_data.verify_unchanged()
  if file_sha256(args.bundle / "plan.json") != config["plan_sha256"]:
    raise RuntimeError("Plan changed during fitting")
  return "complete"


def main():
  if "OMP_NUM_THREADS" not in os.environ:
    torch.set_num_threads(4)
    os.environ["OMP_NUM_THREADS"] = "4"
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bundle", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path)
  parser.add_argument("--preflight-only", action="store_true")
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--learning-rate", type=float, default=3e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--input-ablation", choices=INPUT_ABLATIONS, default="full")
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()
  if (
    args.epochs < 1
    or args.batch_size < 1
    or not math.isfinite(args.learning_rate)
    or args.learning_rate <= 0
    or not math.isfinite(args.weight_decay)
    or args.weight_decay < 0
  ):
    parser.error(
      "Positive epochs/batch/lr and finite nonnegative weight decay required"
    )
  args.bundle = args.bundle.expanduser().resolve()
  if args.output_dir is None:
    parent = ROOT / "artifacts/p10-safety-data"
    parent.mkdir(parents=True, exist_ok=True)
    prefix = (
      "execution-risk-preflight-" if args.preflight_only else "execution-risk-baseline-"
    )
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
  else:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
  print(f"Execution-risk output: {output}", flush=True)
  status: dict[str, Any] = {"status": "preflight", "formal_training_started": False}
  (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
  try:
    status["status"] = train(args, output, status)
  except (Exception, KeyboardInterrupt) as exc:
    status.update(status="error", error=f"{type(exc).__name__}: {exc}")
    raise
  finally:
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
  print(
    f"Execution-risk result: {output}; status={status['status']}; no runtime gate or test inference"
  )


if __name__ == "__main__":
  main()
