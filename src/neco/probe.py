"""Frozen-backbone linear probes and class separation on Flowers102 and Stanford Cars."""

import argparse
import csv
import hashlib
import io
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import DATASETS, _image_transforms
from .layers import NeCOConv2d
from .models import MODELS
from .train import COLAB_DRIVE

DATASETS_TO_PROBE = ("flowers102", "stanford-cars")
SPLITS = ("train", "val", "test")
RIDGE_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
VERSION = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=DATASETS_TO_PROBE, default=DATASETS_TO_PROBE)
    parser.add_argument("--runs-dir", type=Path, nargs="+", help="One or more roots containing training runs.")
    parser.add_argument("--checkpoint", type=Path, nargs="+", help="Use only these saved checkpoints.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--force", action="store_true", help="Recompute completed models.")
    parser.add_argument("--distribution-only", action="store_true",
                        help="Plot test feature distributions for completed reports without refitting probes.")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Use a positive batch size and nonnegative worker count.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Select a GPU runtime or pass --device cpu.")
    colab = COLAB_DRIVE.is_dir()
    in_runtime = any(k in os.environ for k in ("COLAB_RELEASE_TAG", "COLAB_GPU", "COLAB_BACKEND_VERSION"))
    if not colab and in_runtime and not args.output_dir:
        parser.error("Mount Google Drive first or specify --output-dir.")
    base = COLAB_DRIVE / "NeCO" if colab else Path(".")
    if not args.runs_dir:
        args.runs_dir = [base / "runs"]
        if colab:
            args.runs_dir.append(COLAB_DRIVE / "neco_tnnls" / "runs")
    args.output_dir = args.output_dir or base / "probes"
    return args


def discover(args):
    """Use only the standard and fused variants from the paper, including the SiLU control."""
    paths = args.checkpoint or sorted({
        path for root in args.runs_dir for dataset in args.dataset
        for path in root.glob(f"{dataset}_*/*/best.pth")
    })
    selected = defaultdict(dict)
    supported = {"resnet18", "resnet34", "resnet18-original-init"}
    for depth in (18, 34):
        base = f"neco-resnet{depth}-original-init-linear-dendrites-fused"
        supported.update(base + suffix for suffix in ("", "-silu", "-width1.5", "-width2"))
    for path in paths:
        if not args.checkpoint and path.parent.name not in supported:
            continue
        config = torch.load(path, map_location="meta", weights_only=True)["config"]
        dataset = config["dataset"]
        model = config.get("variant") or config["model"]
        if dataset not in args.dataset:
            continue
        if model not in supported:
            raise ValueError(f"Expected a standard or fused ResNet checkpoint: {model}")
        if model in selected[dataset]:
            raise ValueError(f"Multiple {dataset}/{model} checkpoints. Select one with --checkpoint.")
        selected[dataset][model] = path
    if not selected:
        raise FileNotFoundError(f"No compatible checkpoints under {args.runs_dir}")
    return selected


def make_loaders(args, dataset, size, seed):
    splits = DATASETS[dataset].splits(args.data_root, image_size=size, split_seed=seed)
    # All probes see the same deterministic center crops, including the training split.
    splits[0].transform = _image_transforms(size)[1]
    return [
        DataLoader(split, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                   pin_memory=args.device == "cuda")
        for split in splits
    ]


def extract(model, loaders, device, *, stages_only=False):
    """Pool on device before copying each batch. Use every gate, before BN and residual addition."""
    features = defaultdict(list)
    labels = []
    predictions = []
    handles = []

    def capture(name):
        def hook(module, inputs, output):
            features[name].append(output.float().mean(dim=(2, 3)).cpu())
        return hook

    for stage in range(1, 5):
        layer = getattr(model, f"layer{stage}")
        handles.append(layer.register_forward_hook(capture(f"S{stage}")))
        if stages_only:
            continue
        for block, unit in enumerate(layer, 1):
            for conv in (1, 2):
                op = getattr(unit, f"conv{conv}")
                if isinstance(op, NeCOConv2d):
                    prefix = f"S{stage}.B{block}.C{conv}"
                    handles.append(op.dendrite_spatial.register_forward_hook(capture(prefix + ".V")))
                    handles.append(op.register_forward_hook(capture(prefix + ".Y")))
    split_names = ("test",) if stages_only else SPLITS
    try:
        with torch.inference_mode():
            for split, loader in zip(split_names, loaders):
                for images, target in tqdm(loader, desc=split, leave=False):
                    logits = model(images.to(device, non_blocking=True))
                    predictions.append(logits.argmax(1).cpu())
                    labels.append(target.long())
    finally:
        for handle in handles:
            handle.remove()
    counts = [len(loader.dataset) for loader in loaders]
    y = torch.cat(labels).split(counts)
    pred = torch.cat(predictions).split(counts)
    scores = {name: 100 * (p == t).float().mean().item() for name, p, t in zip(split_names, pred, y)}
    return features, counts, y, scores


def scatter_distances(x, labels, classes):
    """Per-image squared distances whose means are the two scatter traces."""
    x = F.normalize(x, dim=1)
    counts = torch.bincount(labels, minlength=classes)
    centers = x.new_zeros(classes, x.shape[1]).index_add_(0, labels, x)
    centers /= counts.clamp_min(1)[:, None]
    own = centers[labels]
    return (own - x.mean(0)).square().sum(1), (x - own).square().sum(1)


def separation(x, labels, classes):
    """Trace ratio on unit-length vectors, weighted by the number of examples per class."""
    between, within = (values.mean() for values in scatter_distances(x, labels, classes))
    if within <= 0:
        raise ValueError("Degenerate within-class scatter.")
    return dict(between=between.item(), within=within.item(), ratio=(between / within).item())


def probe(features, labels, classes):
    """Fit a multiclass ridge classifier with an unregularized intercept."""
    train, val, test = features
    yt, yv, ys = labels
    mean = train.mean(0)
    scale = train.std(0, correction=0).clamp_min(1e-8)
    x = (train - mean) / scale
    targets = F.one_hot(yt, classes).to(x.dtype)
    prior = targets.mean(0)
    # One eigendecomposition serves all penalties on the mean squared loss.
    eigenvalues, vectors = torch.linalg.eigh(x.T @ x / len(x))
    rhs = vectors.T @ (x.T @ (targets - prior) / len(x))
    val_x = ((val - mean) / scale) @ vectors
    best_score = -1
    for penalty in RIDGE_GRID:
        weights = rhs / (eigenvalues.clamp_min(0)[:, None] + penalty)
        predictions = (val_x @ weights + prior).argmax(1)
        score = (predictions == yv).float().mean().item()
        if score > best_score:
            best_score, best_penalty, best_weights = score, penalty, weights
    test_x = ((test - mean) / scale) @ vectors
    predictions = (test_x @ best_weights + prior).argmax(1)
    return dict(penalty=best_penalty, val_top1=100 * best_score,
                test_top1=100 * (predictions == ys).float().mean().item(),
                **separation(test, ys, classes))


def load_model(payload, device):
    config = payload["config"]
    name = config.get("variant") or config["model"]
    spec = DATASETS[config["dataset"]]
    model = MODELS[name].build(spec.num_classes, cifar=spec.small_image_stem)
    model.load_state_dict(payload["model_state"])
    model.requires_grad_(False).eval().to(device)
    if device == "cuda":
        model.to(memory_format=torch.channels_last)
    return model


def analyze(path, payload, loaders, args):
    spec = DATASETS[payload["config"]["dataset"]]
    model = load_model(payload, args.device)
    features, counts, labels, head = extract(model, loaders, args.device)
    if any(len(y.unique()) != spec.num_classes for y in labels):
        raise ValueError("Incomplete class coverage in a split.")
    print(f"Original head test top-1: {head['test']:.2f}%")
    if (path.parent / "result.json").exists():
        archived = json.loads((path.parent / "result.json").read_text())
        if archived["test_epoch"] != payload["epoch"]:
            raise ValueError(f"Checkpoint epoch differs from result.json: {path}")
        print(f"Recorded test top-1: {archived['test']['top1']:.2f}%")
        if abs(head["test"] - archived["test"]["top1"]) > 0.1:
            raise ValueError(f"Original head differs by >0.1 pp. Check data and weights: {path}")
    labels = [part.to(args.device) for part in labels]
    rows = []
    for name in tqdm(list(features), desc="Linear probes"):
        x = torch.cat(features.pop(name)).to(args.device, dtype=torch.float64)
        rows.append(dict(site=name, channels=x.size(1), **probe(x.split(counts), labels, spec.num_classes)))
    return dict(head_top1=head, sizes=dict(zip(SPLITS, counts)), probes=rows)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def short_name(name):
    if name == "resnet18-original-init":
        return "R18 (original init)"
    return name.replace("neco-resnet", "NeCO-R").replace("-original-init-linear-dendrites-fused", "").replace(
        "-width", " ×").replace("-silu", " (fixed)").replace("resnet", "R")


def summarize(output, dataset, reports):
    stages, gates = [], []
    for model, report in reports.items():
        by_site = {row["site"]: row for row in report["probes"]}
        for site, item in by_site.items():
            if "." not in site:
                stages.append(dict(model=model, **item))
            elif site.endswith(".V"):
                after = by_site[site[:-1] + "Y"]
                gates.append(dict(model=model, operator=site[:-2], before_top1=item["test_top1"],
                                  after_top1=after["test_top1"], delta_pp=after["test_top1"] - item["test_top1"],
                                  before_ratio=item["ratio"], after_ratio=after["ratio"]))
    write_csv(output / "stages.csv", stages)
    write_csv(output / "gates.csv", gates)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for model in reports:
        series = [r for r in stages if r["model"] == model]
        for ax, metric in zip(axes, ("test_top1", "ratio")):
            ax.plot([r["site"] for r in series], [r[metric] for r in series],
                    marker="o", label=short_name(model))
    for ax, title in zip(axes, ("Linear probe · test top-1 (%)", "Between / within-class scatter")):
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(dataset)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"stages.{ext}", dpi=200)
    plt.close(fig)
    if gates:
        fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
        for model in reports:
            series = [r for r in gates if r["model"] == model]
            if series:
                ax.plot(range(1, len(series) + 1), [r["delta_pp"] for r in series],
                        marker="o", markersize=3, label=short_name(model))
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.set(xlabel="Operator in forward order", ylabel="Top-1 after − before (pp)", title=dataset)
        ax.legend(frameon=False, ncols=2)
        for ext in ("pdf", "png"):
            fig.savefig(output / f"gates.{ext}", dpi=200)
        plt.close(fig)


def distribution_reports(args, output, dataset):
    """Reuse the exact model selection of the completed comparison, including its widths."""
    paths = sorted(output.glob("*/report.json"))
    if not paths:
        raise FileNotFoundError(f"No probe reports in {output}")
    reports = {p.parent.name: json.loads(p.read_text()) for p in paths}
    keys = {(r["metadata"]["image_size"], r["metadata"]["split_seed"]) for r in reports.values()}
    if len(keys) != 1:
        raise ValueError("The reports use different image sizes or splits.")
    size, seed = keys.pop()
    spec = DATASETS[dataset]
    test = make_loaders(args, dataset, size, seed)[-1]
    rows = []
    for name, report in reports.items():
        meta = report["metadata"]
        path = Path(meta["checkpoint"])
        with io.BytesIO(path.read_bytes()) as raw:
            if hashlib.sha256(raw.getbuffer()).hexdigest() != meta["sha256"]:
                raise ValueError(f"Checkpoint changed since the probe run: {path}")
            payload = torch.load(raw, map_location="cpu", weights_only=True)
        model = load_model(payload, args.device)
        print(f"Extracting test features: {dataset}/{name}", flush=True)
        features, counts, labels, _ = extract(model, [test], args.device, stages_only=True)
        if counts[0] != report["sizes"]["test"]:
            raise ValueError(f"Test split size differs from the report: {name}")
        for site, parts in features.items():
            vectors = torch.cat(parts).double()
            between, within = scatter_distances(vectors, labels[0], spec.num_classes)
            for index, (label, b, w) in enumerate(zip(labels[0].tolist(), between.tolist(), within.tolist())):
                rows.append(dict(model=name, site=site, image_index=index, label=label, between=b, within=w))
    return rows


def plot_distributions(args):
    """Show empirical cumulative distributions without a projection or smoothing."""
    for dataset in args.dataset:
        output = args.output_dir / dataset
        rows = distribution_reports(args, output, dataset)
        write_csv(output / "feature_distances.csv", rows)
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharey=True, layout="constrained")
        models = sorted({r["model"] for r in rows}, key=lambda n: (n.startswith("neco"), n))
        for col in range(4):
            site = f"S{col + 1}"
            axes[0, col].set_title(f"Stage {col + 1}")
            for row, metric in enumerate(("between", "within")):
                ax = axes[row, col]
                for name in models:
                    values = sorted(r[metric] for r in rows if r["model"] == name and r["site"] == site)
                    cumulative = torch.arange(1, len(values) + 1).numpy() / len(values)
                    ax.step(values, cumulative, where="post", label=short_name(name),
                            linestyle="--" if not name.startswith("neco") else "-", linewidth=1.6)
                ax.set_ylim(0, 1.01)
                ax.grid(alpha=0.2)
                ax.set_xlabel("Squared distance")
        axes[0, 0].set_ylabel("Class center to global mean\nCumulative fraction")
        axes[1, 0].set_ylabel("Image to class center\nCumulative fraction")
        fig.suptitle(f"{dataset} · Unit-normalized test features")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(output / f"feature_distributions.{ext}", dpi=200)
        plt.close(fig)
        print(f"Saved feature distributions to {output}")


def main(argv=None):
    args = parse_args(argv)
    if args.distribution_only:
        plot_distributions(args)
        return
    runs = discover(args)
    for dataset in args.dataset:
        if dataset not in runs:
            print(f"No checkpoints for {dataset}; skipping.")
            continue
        print(f"{dataset}: {len(runs[dataset])} checkpoints")
        for depth in (18, 34):
            base = f"neco-resnet{depth}-original-init-linear-dendrites-fused"
            if base in runs[dataset] and base + "-silu" not in runs[dataset]:
                print(f"No fused fixed-threshold R{depth} checkpoint; V/Y changes alone cannot isolate learning.")
        output = args.output_dir / dataset
        output.mkdir(parents=True, exist_ok=True)
        reports = {}
        loaders = None
        split_key = None
        for name, path in runs[dataset].items():
            with io.BytesIO(path.read_bytes()) as raw:
                digest = hashlib.sha256(raw.getbuffer()).hexdigest()
                payload = torch.load(raw, map_location="cpu", weights_only=True)
            config = payload["config"]
            key = (config.get("image_size", 224), config.get("split_seed", 42))
            if split_key is not None and key != split_key:
                raise ValueError(f"Different split or input size for {dataset}: {path}")
            split_key = key
            target = output / name
            target.mkdir(exist_ok=True)
            cache = target / "report.json"
            metadata = dict(version=VERSION, checkpoint=str(path), epoch=payload["epoch"], sha256=digest,
                            image_size=key[0], split_seed=key[1], ridge_grid=list(RIDGE_GRID))
            if cache.exists() and not args.force:
                saved = json.loads(cache.read_text())
                if saved["metadata"] == metadata:
                    reports[name] = saved
                    print(f"Restored {dataset}/{name}")
                    continue
            if loaders is None:
                loaders = make_loaders(args, dataset, *key)
            print(f"Probing {dataset}/{name} at epoch {payload['epoch']}", flush=True)
            report = analyze(path, payload, loaders, args)
            report["metadata"] = metadata
            write_csv(target / "probes.csv", report["probes"])
            temp = cache.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2))
            temp.replace(cache)
            reports[name] = report
            print(f"Saved {target}")
            if args.wandb_mode != "disabled":
                import wandb
                with wandb.init(project=f"neco-vision-{dataset}", group="linear-probes", name=name,
                                config=metadata, dir=str(target), mode=args.wandb_mode) as run:
                    run.log({f"probe/{r['site']}/{metric}": r[metric] for r in report["probes"]
                             for metric in ("test_top1", "ratio")})
        summarize(output, dataset, reports)
        print(f"Summary: {output}")


if __name__ == "__main__":
    main()
