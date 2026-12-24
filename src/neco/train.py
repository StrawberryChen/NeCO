"""Run a NeCO image classification experiment."""

import argparse
import csv
import json
import math
import os
import platform
import random
import uuid
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .data import DATASETS, build_loaders
from .models import MODELS
from .recipes import RECIPES


COLAB_DRIVE = Path("/content/drive/MyDrive")


SUITES = {
    "resnet18-replacement": ("resnet18", "neco-resnet18"),
    "neconet18-ablation": (
        "relu-gate", "relu-no-gate", "sigmoid-gate", "sigmoid-no-gate",
    ),
    "mobilenetv1": ("mobilenetv1", "bsconv-u-mobilenetv1", "neco-mobilenetv1"),
    "neco-width": (
        "neco-resnet18-original-init-linear-dendrites-fused",
        "neco-resnet18-original-init-linear-dendrites-fused-width1.5",
        "neco-resnet18-original-init-linear-dendrites-fused-width2",
    ),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="flowers102", help="Default: flowers102.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=MODELS, help="Train one model. Default: neco-resnet18.")
    selection.add_argument("--experiment", choices=SUITES, help="Train a preset comparison instead.")
    parser.add_argument("--variant", help="Train one member of a comparison selected with --experiment.")
    parser.add_argument("--recipe", choices=RECIPES, help="Use a training recipe other than the dataset default.")
    parser.add_argument("--data-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-checkpoint", type=Path,
                      help="Recover test results from a completed training run's checkpoint.")
    mode.add_argument("--preflight-batches", type=int,
                      help="Run up to N training and validation batches without writing run files.")
    parser.add_argument("--resume", action="store_true",
                        help="Save full training state every epoch and continue from latest.pth if it exists.")
    parser.add_argument("--output-dir", type=Path,
                        help="Results directory. Defaults to MyDrive/NeCO/runs in Colab and runs locally.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int, help="Input image size. Defaults to the dataset size.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42, help="Seed for validation holdouts.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA autocast during training.")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="disabled")
    parser.add_argument("--project", help="W&B project name. Defaults to neco-vision-<dataset>.")
    args = parser.parse_args(argv)
    if args.evaluate_checkpoint is not None:
        return args
    args.data_root = args.data_root or Path("data")
    if args.output_dir is None:
        if COLAB_DRIVE.is_dir():
            args.output_dir = COLAB_DRIVE / "NeCO" / "runs"
        elif args.preflight_batches is None and any(
            key in os.environ for key in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION")
        ):
            parser.error("Mount Google Drive in a Colab cell with drive.mount('/content/drive'), "
                         "or specify --output-dir explicitly.")
        else:
            args.output_dir = Path("runs")
    if args.variant:
        if args.model:
            parser.error("Choose --model or --variant, not both.")
        args.experiment = args.experiment or "resnet18-replacement"
        if args.variant not in SUITES[args.experiment]:
            parser.error(f"Choose one of {', '.join(SUITES[args.experiment])} for --variant.")
    if args.experiment is None:
        args.model = args.model or "neco-resnet18"

    dataset = DATASETS[args.dataset]
    args.project = args.project or f"neco-vision-{args.dataset}"
    args.recipe = args.recipe or dataset.recipe
    if args.batch_size is None:
        args.batch_size = RECIPES[args.recipe].batch_size
    if args.image_size is None:
        args.image_size = dataset.image_size
    if min(args.epochs, args.eval_every, args.batch_size, args.image_size) < 1:
        parser.error("Epochs, validation interval, batch size, and image size must be positive.")
    if min(args.workers, args.seed, args.split_seed) < 0:
        parser.error("Workers and seeds must be nonnegative.")
    if args.preflight_batches is not None:
        if args.preflight_batches < 1:
            parser.error("--preflight-batches must be positive.")
        if args.experiment and not args.variant:
            parser.error("--preflight-batches requires one model or one --variant.")
    if dataset.fixed_image_size and args.image_size != dataset.image_size:
        parser.error(f"{args.dataset} uses {dataset.image_size}x{dataset.image_size} images.")
    return args


def build_model(args, name):
    dataset = DATASETS[args.dataset]
    return MODELS[name].build(dataset.num_classes, cifar=dataset.small_image_stem)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def run_epoch(model, loader, device, label, classes, *, optimizer=None, scaler=None, channels_last=False,
              grad_clip=0.0, max_batches=None):
    training = optimizer is not None
    model.train(training)
    total = 0
    loss_sum = torch.zeros((), device=device)
    top5 = torch.zeros((), dtype=torch.long, device=device)
    counts = torch.zeros(3, classes, dtype=torch.long, device=device)
    actual, predicted, correct = counts.unbind()
    batches = loader if max_batches is None else islice(loader, max_batches)
    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(batches, total=num_batches, desc=label, leave=False, mininterval=1.0):
            images = images.to(device, non_blocking=True)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=training and scaler.is_enabled()):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
            if training:
                scaler.scale(loss).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

            loss_sum += loss.detach() * labels.numel()
            total += labels.numel()
            pred = logits.detach().topk(min(5, classes), dim=1).indices
            matches = pred.eq(labels[:, None])
            top5 += matches.any(dim=1).sum()
            ones = torch.ones_like(labels)
            actual.scatter_add_(0, labels, ones)
            predicted.scatter_add_(0, pred[:, 0], ones)
            correct.scatter_add_(0, labels, matches[:, 0].long())

    if not total:
        raise ValueError(f"{label} has no samples.")
    precision = correct / predicted.clamp_min(1)
    recall = correct / actual.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return {
        "ce_loss": loss_sum.item() / total,
        "top1": 100 * correct.sum().item() / total,
        "top5": 100 * top5.item() / total,
        "precision_macro": 100 * precision.mean().item(),
        "recall_macro": 100 * recall.mean().item(),
        "f1_macro": 100 * f1.mean().item(),
    }


def _training_components(args, variant, device, recipe, channels_last):
    model = build_model(args, variant).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = recipe.build_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp)
    return model, optimizer, scaler


def _preflight(args, variant):
    device = torch.device(args.device)
    recipe = RECIPES[args.recipe]
    channels_last = recipe.channels_last and device.type == "cuda"
    classes = DATASETS[args.dataset].num_classes
    _seed(args.seed)
    train, val, _ = build_loaders(args)
    model, optimizer, scaler = _training_components(args, variant, device, recipe, channels_last)
    for group in optimizer.param_groups:
        group["lr"] = recipe.learning_rate(1, args.epochs)
    print(f"Preflight {variant} | {len(train.dataset):,} train / {len(val.dataset):,} val "
          f"| batch size {args.batch_size}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    train_scores = run_epoch(model, train, device, "Preflight train", classes, optimizer=optimizer,
                             scaler=scaler, channels_last=channels_last, grad_clip=recipe.grad_clip,
                             max_batches=args.preflight_batches)
    seconds = perf_counter() - start
    if not optimizer.state:
        raise RuntimeError("Preflight made no optimizer updates. Check the training precision and gradients.")
    val_scores = run_epoch(model, val, device, "Preflight val", classes,
                           channels_last=channels_last, max_batches=args.preflight_batches)
    if not all(math.isfinite(scores["ce_loss"]) for scores in (train_scores, val_scores)):
        raise RuntimeError("Preflight produced a nonfinite loss.")
    samples = min(len(train.dataset), args.preflight_batches * args.batch_size)
    print(f"Preflight passed | train loss {train_scores['ce_loss']:.4f} "
          f"| val loss {val_scores['ce_loss']:.4f} | {samples / seconds:.1f} train images/s", flush=True)
    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved(device) / 2**30
        print(f"Preflight CUDA peak reserved: {peak:.2f} GiB", flush=True)


@torch.inference_mode()
def benchmark_inference(model, device, image_size, channels_last):
    model.eval()
    image = torch.zeros(1, 3, image_size, image_size, device=device)
    if channels_last:
        image = image.contiguous(memory_format=torch.channels_last)
    for _ in range(20):
        model(image)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
    times = []
    for _ in range(100):
        start = perf_counter()
        model(image)
        if is_cuda:
            torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)
    hardware = torch.cuda.get_device_name(device) if is_cuda else f"CPU {platform.machine()}"
    return {"inference_batch1_ms": median(times), "inference_device": hardware}


def _save_payload(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _save_checkpoint(path, model, epoch, config):
    _save_payload(path, {"model_state": model.state_dict(), "epoch": epoch, "config": config})


def _capture_rng(loaders, device):
    name, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loaders": [loader.generator.get_state() for loader in loaders],
    }


def _restore_rng(state, loaders, device):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    for loader, generator_state in zip(loaders, state["loaders"]):
        loader.generator.set_state(generator_state)


def _save_training_state(path, model, optimizer, scaler, config, records, best, best_model, rng, run_id):
    _save_payload(path, {
        "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(), "config": config,
        "epoch": records[-1]["epoch"] if records else 0,
        "records": records, "best": best, "best_model": best_model,
        "rng": rng, "wandb_run_id": run_id,
    })


def _test_result(model, test, device, config, best, test_epoch):
    recipe = RECIPES[config["recipe"]]
    channels_last = recipe.channels_last and device.type == "cuda"
    classes = DATASETS[config["dataset"]].num_classes
    scores = run_epoch(model, test, device, "Final test", classes, channels_last=channels_last)
    scores["top1_error"] = 100 - scores["top1"]
    result = {"config": config, "test_epoch": test_epoch, "test": scores, "best_validation": best}
    if MODELS[config["variant"]].benchmark:
        result["benchmark"] = benchmark_inference(model, device, config["image_size"], channels_last)
    return result


def _save_result(output, result):
    temporary = output / "result.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "result.json")
    print(f"{result['config']['variant']} | Test Top-1 {result['test']['top1']:.2f}% "
          f"at epoch {result['test_epoch']}", flush=True)


def evaluate_checkpoint(checkpoint, device, data_root=None):
    """Recreate local results from the weights and history of a completed run."""
    output = checkpoint.parent
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    recipe = RECIPES[config["recipe"]]
    with (output / "history.jsonl").open(encoding="utf-8") as history:
        records = [json.loads(line) for line in history]
    if not records or records[-1]["epoch"] != config["epochs"]:
        raise ValueError("Training history does not contain the final epoch.")
    best_record = max((row for row in records if "val/top1" in row), key=lambda row: row["val/top1"])
    best = {"epoch": best_record["epoch"], **{
        key.removeprefix("val/"): value for key, value in best_record.items() if key.startswith("val/")
    }}
    expected_epoch = best["epoch"] if recipe.best_checkpoint else config["epochs"]
    if payload["epoch"] != expected_epoch:
        raise ValueError(f"Expected the checkpoint from epoch {expected_epoch}, found epoch {payload['epoch']}.")

    args = argparse.Namespace(**{**config, "device": device.type, "data_root": data_root or config["data_root"]})
    _, _, test = build_loaders(args)
    variant = config["variant"]
    model = build_model(args, variant).to(device)
    if recipe.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(payload["model_state"])
    _save_result(output, _test_result(model, test, device, config, best, expected_epoch))
    _write_summary(output.parent, SUITES.get(config["experiment"], (variant,)))


def train_variant(args, variant, output, config, group):
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pth"
    history_path = output / "history.jsonl"
    if latest.is_file() and not args.resume:
        raise ValueError(f"Resumable training state exists at {latest}. Pass --resume to continue.")
    if args.resume and not latest.is_file() and history_path.is_file() and history_path.stat().st_size:
        raise ValueError(f"Existing training history has no resumable state at {latest}. Choose another --output-dir.")
    saved = torch.load(latest, map_location="cpu", weights_only=True) if args.resume and latest.is_file() else None
    device = torch.device(args.device)
    recipe = RECIPES[args.recipe]
    channels_last = recipe.channels_last and device.type == "cuda"
    classes = DATASETS[args.dataset].num_classes
    _seed(args.seed)
    train, val, test = build_loaders(args)
    model, optimizer, scaler = _training_components(args, variant, device, recipe, channels_last)
    params = sum(p.numel() for p in model.parameters())
    config = {**config, "params": params, "train_images": len(train.dataset),
              "val_images": len(val.dataset), "test_images": len(test.dataset),
              "test_selection": "best validation Top-1" if recipe.best_checkpoint else "fixed final epoch",
              "recipe_settings": asdict(recipe)}
    best = None
    best_model = None
    records = []
    start_epoch = 1
    checkpoint = output / ("best.pth" if recipe.best_checkpoint else "final.pth")
    run_id = uuid.uuid4().hex[:8] if args.resume and args.wandb_mode != "disabled" else None
    loaders = (train, val, test)
    if saved is not None:
        if saved["config"] != config:
            raise ValueError(f"Saved configuration differs in {latest}. Use the original arguments or another --output-dir.")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scaler.load_state_dict(saved["scaler_state"])
        records = saved["records"]
        best = saved["best"]
        best_model = saved["best_model"]
        start_epoch = saved["epoch"] + 1
        run_id = saved["wandb_run_id"]
        print(f"Resume {variant} from completed epoch {saved['epoch']}/{args.epochs}", flush=True)

    log_run = None
    if args.wandb_mode != "disabled":
        import wandb
        resume_options = {"id": run_id, "resume": "allow"} if args.resume else {}
        log_run = wandb.init(project=args.project, group=group, name=variant, config=config,
                             mode=args.wandb_mode, dir=str(output), **resume_options)

    print(f"{variant} | parameters: {params:,} | train/val/test: "
          f"{len(train.dataset)}/{len(val.dataset)}/{len(test.dataset)}", flush=True)
    try:
        if saved is not None:
            if log_run is not None:
                for record in records:
                    if record["epoch"] >= log_run.step:
                        log_run.log(record, step=record["epoch"], commit=True)
            _restore_rng(saved["rng"], loaders, device)
            del saved
        elif args.resume:
            _save_training_state(latest, model, optimizer, scaler, config, records, best, best_model,
                                 _capture_rng(loaders, device), run_id)

        with history_path.open("w", encoding="utf-8") as history:
            for record in records:
                history.write(json.dumps(record) + "\n")
            history.flush()
            for epoch in range(start_epoch, args.epochs + 1):
                start = perf_counter()
                lr = recipe.learning_rate(epoch, args.epochs)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                metrics = run_epoch(model, train, device, f"Train {epoch}/{args.epochs}", classes,
                                    optimizer=optimizer, scaler=scaler, channels_last=channels_last,
                                    grad_clip=recipe.grad_clip)
                if not math.isfinite(metrics["ce_loss"]):
                    raise RuntimeError(f"Nonfinite training loss at epoch {epoch}; epoch state was not saved.")
                record = {"epoch": epoch, "lr": lr, "train/seconds": perf_counter() - start,
                          **{f"train/{key}": value for key, value in metrics.items()}}
                line = f"Epoch {epoch}/{args.epochs} | Train Top-1 {metrics['top1']:.2f}%"
                improved = False
                if epoch % args.eval_every == 0 or epoch == args.epochs:
                    scores = run_epoch(model, val, device, f"Val {epoch}/{args.epochs}", classes,
                                       channels_last=channels_last)
                    if not math.isfinite(scores["ce_loss"]):
                        raise RuntimeError(f"Nonfinite validation loss at epoch {epoch}; epoch state was not saved.")
                    record.update({f"val/{key}": value for key, value in scores.items()})
                    line += f" | Val Top-1 {scores['top1']:.2f}%"
                    if best is None or scores["top1"] > best["top1"]:
                        best = {"epoch": epoch, **scores}
                        improved = True
                        if recipe.best_checkpoint:
                            if args.resume:
                                best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                            else:
                                _save_checkpoint(checkpoint, model, epoch, config)
                if args.resume:
                    records.append(record)
                    _save_training_state(latest, model, optimizer, scaler, config, records, best, best_model,
                                         _capture_rng(loaders, device), run_id)
                    if improved and recipe.best_checkpoint:
                        _save_checkpoint(checkpoint, model, epoch, config)
                history.write(json.dumps(record) + "\n")
                history.flush()
                if log_run is not None:
                    if args.resume:
                        log_run.log(record, step=epoch, commit=True)
                    else:
                        log_run.log(record)
                print(line, flush=True)

        test_epoch = args.epochs
        if recipe.best_checkpoint:
            if args.resume:
                model.load_state_dict(best_model)
                test_epoch = best["epoch"]
                _save_checkpoint(checkpoint, model, test_epoch, config)
            else:
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(payload["model_state"])
                test_epoch = payload["epoch"]
        else:
            _save_checkpoint(checkpoint, model, test_epoch, config)
        result = _test_result(model, test, device, config, best, test_epoch)
        if not args.resume:
            _save_result(output, result)
        if log_run is not None:
            scores = result["test"]
            test_metrics = {f"test/{key}": value for key, value in scores.items()}
            if args.resume:
                log_run.log(test_metrics, step=args.epochs + 1, commit=True)
            else:
                log_run.log(test_metrics)
            log_run.summary.update({
                "test_top1": scores["top1"],
                "test_top5": scores["top5"],
                "test_epoch": test_epoch,
                "best_val_top1": best["top1"],
                "best_val_epoch": best["epoch"],
                **result.get("benchmark", {}),
            })
        if args.resume:
            _save_result(output, result)
    finally:
        if log_run is not None:
            log_run.finish()


def _write_summary(output, variants):
    rows = []
    for variant in variants:
        path = output / variant / "result.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "variant": variant, "params": result["config"]["params"],
            "best_val_top1": result["best_validation"]["top1"],
            "best_val_epoch": result["best_validation"]["epoch"],
            "test_epoch": result["test_epoch"], "test_top1": result["test"]["top1"],
            "test_top5": result["test"]["top5"], "test_top1_error": result["test"]["top1_error"],
            **result.get("benchmark", {}),
        })
    temporary = output / "summary.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "summary.csv")


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; enable a GPU or pass --device cpu.")
    if args.evaluate_checkpoint is not None:
        evaluate_checkpoint(args.evaluate_checkpoint, torch.device(args.device), args.data_root)
        return
    if args.preflight_batches is not None:
        _preflight(args, args.variant or args.model)
        return
    group = f"{args.dataset}_{args.experiment or args.model}_e{args.epochs}_seed{args.seed}"
    if args.recipe != DATASETS[args.dataset].recipe:
        group += f"_{args.recipe}"
    output = args.output_dir / group
    # A single-variant launch and a whole-suite launch share completed results.
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("output_dir", "variant", "model", "evaluate_checkpoint", "resume", "preflight_batches")}
    variants = SUITES[args.experiment] if args.experiment else (args.model,)
    for variant in (args.variant,) if args.variant else variants:
        variant_config = dict(config, model=variant, variant=variant)
        result_path = output / variant / "result.json"
        if result_path.is_file():
            saved = json.loads(result_path.read_text(encoding="utf-8"))["config"]
            saved.setdefault("recipe", DATASETS[args.dataset].recipe)
            saved.setdefault("model", saved.get("variant"))
            # The W&B destination can change without invalidating completed training results.
            if any(saved.get(key) != value for key, value in variant_config.items() if key != "project"):
                raise ValueError(f"Saved configuration differs in {result_path}. Choose another --output-dir.")
            print(f"Skip completed variant: {variant}", flush=True)
        else:
            train_variant(args, variant, result_path.parent, variant_config, group)
        _write_summary(output, variants)


if __name__ == "__main__":
    main()
