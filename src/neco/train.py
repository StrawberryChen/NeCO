"""Run a NeCO image classification experiment."""

import argparse
import csv
import json
import math
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from .data import build_loaders
from .models import OriginalNeCONet18, mobilenet_v1, neco_resnet18, standard_resnet18


SUITES = {
    "resnet18-replacement": ("resnet18", "neco-resnet18"),
    "neconet18-ablation": (
        "relu-gate", "relu-no-gate", "sigmoid-gate", "sigmoid-no-gate",
    ),
    "mobilenetv1": ("mobilenetv1", "bsconv-u-mobilenetv1", "neco-mobilenetv1"),
}

CLASS_COUNTS = {"cifar10": 10, "flowers102": 102}
SGD_MILESTONES = (100, 150, 180)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=CLASS_COUNTS, required=True)
    parser.add_argument("--experiment", choices=SUITES, default="resnet18-replacement")
    parser.add_argument("--variant", help="Train only the named variant in the selected experiment.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--image-size", type=int, help="Flowers102 input size, default 224.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42, help="Seed for the CIFAR-10 validation holdout.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA autocast during training.")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="disabled")
    parser.add_argument("--project", default="neco-vision")
    args = parser.parse_args(argv)
    cifar = args.dataset == "cifar10"
    if args.batch_size is None:
        args.batch_size = 128 if cifar else 32
    if args.image_size is None:
        args.image_size = 32 if cifar else 224
    if min(args.epochs, args.eval_every, args.batch_size, args.image_size) < 1 or args.workers < 0:
        parser.error("Epochs, validation interval, batch size, and image size must be positive; workers may be zero.")
    if cifar and args.image_size != 32:
        parser.error("The CIFAR-10 recipe uses 32x32 images.")
    if args.variant and args.variant not in SUITES[args.experiment]:
        parser.error(f"Choose one of {', '.join(SUITES[args.experiment])} for --variant.")
    return args


def build_model(args, variant):
    classes = CLASS_COUNTS[args.dataset]
    cifar = args.dataset == "cifar10"
    if args.experiment == "resnet18-replacement":
        factory = standard_resnet18 if variant == "resnet18" else neco_resnet18
        return factory(classes, cifar=cifar)
    if args.experiment == "neconet18-ablation":
        return OriginalNeCONet18(classes, cifar=cifar, activation=variant.split("-")[0],
                                 disable_soma_gate=variant.endswith("-no-gate"))
    operator = {"mobilenetv1": "conv", "bsconv-u-mobilenetv1": "bsconv-u", "neco-mobilenetv1": "neco"}[variant]
    return mobilenet_v1(classes, cifar=cifar, operator=operator)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _optimizer(model, cifar):
    if cifar:
        return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    return torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)


def _learning_rate(epoch, epochs, cifar):
    if cifar:
        return 0.1 * 0.1 ** sum(epoch > milestone for milestone in SGD_MILESTONES)
    if epoch <= 5:
        return 5e-4 * epoch / 5
    progress = (epoch - 1 - 5) / max(1, epochs - 5)
    return 1e-6 + (5e-4 - 1e-6) * (1.0 + math.cos(math.pi * progress)) / 2.0


def run_epoch(model, loader, device, label, classes, *, optimizer=None, scaler=None, channels_last=False,
              grad_clip=0.0):
    training = optimizer is not None
    model.train(training)
    total = 0
    loss_sum = torch.zeros((), device=device)
    top5 = torch.zeros((), dtype=torch.long, device=device)
    confusion = torch.zeros(classes * classes, dtype=torch.long, device=device)
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=label, leave=False, mininterval=1.0):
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
            pred = logits.detach().topk(5, dim=1).indices
            top5 += pred.eq(labels[:, None]).any(dim=1).sum()
            confusion += torch.bincount(labels * classes + pred[:, 0], minlength=confusion.numel())

    confusion = confusion.reshape(classes, classes).float()
    correct = confusion.diag()
    precision = correct / confusion.sum(dim=0).clamp_min(1)
    recall = correct / confusion.sum(dim=1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return {
        "ce_loss": loss_sum.item() / total,
        "top1": 100 * correct.sum().item() / total,
        "top5": 100 * top5.item() / total,
        "precision_macro": 100 * precision.mean().item(),
        "recall_macro": 100 * recall.mean().item(),
        "f1_macro": 100 * f1.mean().item(),
    }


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


def _save_checkpoint(path, model, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save({"model_state": model.state_dict(), "epoch": epoch}, temporary)
    temporary.replace(path)


def train_variant(args, variant, output, config, group):
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    cifar = args.dataset == "cifar10"
    channels_last = not cifar and device.type == "cuda"
    classes = CLASS_COUNTS[args.dataset]
    _seed(args.seed)
    train, val, test = build_loaders(args)
    model = build_model(args, variant).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    params = sum(p.numel() for p in model.parameters())
    config = {**config, "params": params, "train_images": len(train.dataset),
              "val_images": len(val.dataset), "test_images": len(test.dataset),
              "test_selection": "fixed final epoch" if cifar else "best validation Top-1"}
    optimizer = _optimizer(model, cifar)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and args.amp)
    best = None
    checkpoint = output / ("final.pth" if cifar else "best.pth")
    log_run = None
    if args.wandb_mode != "disabled":
        import wandb
        log_run = wandb.init(project=args.project, group=group, name=variant, config=config,
                             mode=args.wandb_mode, dir=str(output))

    print(f"{variant} | parameters: {params:,} | train/val/test: "
          f"{len(train.dataset)}/{len(val.dataset)}/{len(test.dataset)}", flush=True)
    try:
        with (output / "history.jsonl").open("w", encoding="utf-8") as history:
            for epoch in range(1, args.epochs + 1):
                start = perf_counter()
                lr = _learning_rate(epoch, args.epochs, cifar)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr
                metrics = run_epoch(model, train, device, f"Train {epoch}/{args.epochs}", classes,
                                    optimizer=optimizer, scaler=scaler, channels_last=channels_last,
                                    grad_clip=0.0 if cifar else 1.0)
                record = {"epoch": epoch, "lr": lr, "train/seconds": perf_counter() - start,
                          **{f"train/{key}": value for key, value in metrics.items()}}
                line = f"Epoch {epoch}/{args.epochs} | Train Top-1 {metrics['top1']:.2f}%"
                if epoch % args.eval_every == 0 or epoch == args.epochs:
                    scores = run_epoch(model, val, device, f"Val {epoch}/{args.epochs}", classes,
                                       channels_last=channels_last)
                    record.update({f"val/{key}": value for key, value in scores.items()})
                    line += f" | Val Top-1 {scores['top1']:.2f}%"
                    if best is None or scores["top1"] > best["top1"]:
                        best = {"epoch": epoch, **scores}
                        if not cifar:
                            _save_checkpoint(checkpoint, model, epoch)
                history.write(json.dumps(record) + "\n")
                history.flush()
                if log_run is not None:
                    log_run.log(record)
                print(line, flush=True)

        test_epoch = args.epochs
        if cifar:
            _save_checkpoint(checkpoint, model, test_epoch)
        else:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["model_state"])
            test_epoch = payload["epoch"]
        scores = run_epoch(model, test, device, "Final test", classes, channels_last=channels_last)
        scores["top1_error"] = 100 - scores["top1"]
        result = {"config": config, "test_epoch": test_epoch, "test": scores, "best_validation": best}
        if args.experiment == "mobilenetv1":
            result["benchmark"] = benchmark_inference(model, device, args.image_size, channels_last)
        if log_run is not None:
            log_run.log({f"test/{key}": value for key, value in scores.items()})
            log_run.summary.update(test_top1=scores["top1"], test_top5=scores["top5"], test_epoch=test_epoch,
                                   best_val_top1=best["top1"], best_val_epoch=best["epoch"],
                                   **result.get("benchmark", {}))
        temporary = output / "result.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "result.json")
        print(f"{variant} | Test Top-1 {scores['top1']:.2f}% at epoch {test_epoch}", flush=True)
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
    group = f"{args.dataset}_{args.experiment}_e{args.epochs}_seed{args.seed}"
    output = args.output_dir / group
    # A single-variant launch and a whole-suite launch share completed results.
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key not in ("output_dir", "variant")}
    variants = SUITES[args.experiment]
    for variant in (args.variant,) if args.variant else variants:
        variant_config = dict(config, variant=variant)
        result_path = output / variant / "result.json"
        if result_path.is_file():
            saved = json.loads(result_path.read_text(encoding="utf-8"))["config"]
            if any(saved.get(key) != value for key, value in variant_config.items()):
                raise ValueError(f"Saved configuration differs in {result_path}. Choose another --output-dir.")
            print(f"Skip completed variant: {variant}", flush=True)
        else:
            train_variant(args, variant, result_path.parent, variant_config, group)
        _write_summary(output, variants)


if __name__ == "__main__":
    main()
