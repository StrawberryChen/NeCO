"""Analyze the dendritic responses and somatic thresholds of a trained NeCO model."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from .data import DATASETS, build_loaders
from .layers import NeCOConv2d
from .models import MODELS
from .recipes import RECIPES


class ChannelMoments:
    """Accumulate per-channel moments over all images and spatial positions."""

    def __init__(self, channels):
        self.count = 0
        self.total = np.zeros(channels, dtype=np.float64)
        self.total_squares = np.zeros(channels, dtype=np.float64)
        self.negative = np.zeros(channels, dtype=np.int64)

    def update(self, tensor):
        values = tensor.detach().float()
        count = values.numel() // values.shape[1]
        variance, mean = torch.var_mean(values, dim=(0, 2, 3), correction=0)
        mean = mean.cpu().double().numpy()
        variance = variance.cpu().double().numpy()
        self.count += count
        self.total += count * mean
        self.total_squares += count * (variance + mean ** 2)
        self.negative += (values < 0).sum(dim=(0, 2, 3)).cpu().numpy()

    def summary(self):
        mean = self.total / self.count
        variance = np.maximum(self.total_squares / self.count - mean ** 2, 0)
        return {
            "mean": mean,
            "std": np.sqrt(variance),
            "negative_fraction": self.negative / self.count,
        }


class ResponseSamples:
    """Sample spatial positions uniformly across a split without retaining full feature maps."""

    def __init__(self, images, sample_size, rng):
        self.images = images
        self.sample_size = sample_size
        self.rng = rng
        self.positions = None
        self.offset = 0
        self.values = []

    def update(self, tensor):
        batch, _, height, width = tensor.shape
        spatial_size = height * width
        if self.positions is None:
            total = self.images * spatial_size
            self.positions = np.sort(self.rng.choice(total, size=min(total, self.sample_size), replace=False))
        end_offset = self.offset + batch * spatial_size
        start, end = np.searchsorted(self.positions, (self.offset, end_offset))
        indices = torch.as_tensor(self.positions[start:end] - self.offset, device=tensor.device)
        if indices.numel():
            image = indices // spatial_size
            position = indices % spatial_size
            samples = tensor[image, :, position // width, position % width]
            self.values.append(samples.detach().float().cpu().numpy())
        self.offset = end_offset

    def quantiles(self):
        return np.quantile(np.concatenate(self.values, axis=0), (0.05, 0.25, 0.5, 0.75, 0.95), axis=0)


class LayerStatistics:
    """Collect the three computational stages of one NeCO operator via forward hooks."""

    def __init__(self, layer, images, classes, sample_size, rng):
        self.layer = layer
        self.theta = layer.soma_theta.detach().cpu().double().numpy().copy()
        channels = len(self.theta)
        self.moments = {name: ChannelMoments(channels) for name in ("D", "V", "g", "Y")}
        self.samples = ResponseSamples(images, sample_size, rng)
        self.above_threshold = np.zeros(channels, dtype=np.int64)
        self.class_gate_sum = torch.zeros(classes, channels, dtype=torch.float64)
        self.labels = None
        self.handles = [
            layer.dendrite_spatial.register_forward_hook(self.capture_spatial),
            layer.soma_gate.register_forward_hook(self.capture_gate),
            layer.register_forward_hook(self.capture_output),
        ]

    def capture_spatial(self, _module, inputs, output):
        self.moments["D"].update(inputs[0])
        self.moments["V"].update(output)
        self.samples.update(output)
        threshold = self.layer.soma_theta.detach().view(1, -1, 1, 1)
        self.above_threshold += (output > threshold).sum(dim=(0, 2, 3)).cpu().numpy()

    def capture_gate(self, _module, _inputs, output):
        self.moments["g"].update(output)
        image_mean = output.detach().float().mean(dim=(2, 3)).cpu().double()
        self.class_gate_sum.index_add_(0, self.labels, image_mean)

    def capture_output(self, _module, _inputs, output):
        self.moments["Y"].update(output)

    def close(self):
        for handle in self.handles:
            handle.remove()

    def summary(self):
        result = {"theta": self.theta}
        for name, moments in self.moments.items():
            result.update({f"{name}_{key}": value for key, value in moments.summary().items()})
        result["relative_threshold"] = (self.theta - result["V_mean"]) / (result["V_std"] + 1e-8)
        result["above_threshold_fraction"] = self.above_threshold / self.moments["V"].count
        for name, quantile in zip(("q05", "q25", "q50", "q75", "q95"), self.samples.quantiles()):
            result[f"V_{name}"] = quantile
        return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Saved best.pth or final.pth.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to analysis/<split> next to the checkpoint.")
    parser.add_argument("--data-root", type=Path, help="Override the dataset cache path in the checkpoint.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--samples-per-channel", type=int, default=2048,
                        help="Uniform spatial samples used for response quantiles.")
    parser.add_argument("--analysis-seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.samples_per_channel < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("Batch size and samples per channel must be positive.")
    if args.analysis_seed < 0 or (args.workers is not None and args.workers < 0):
        parser.error("Analysis seed and workers must be nonnegative.")
    args.output_dir = args.output_dir or args.checkpoint.parent / "analysis" / args.split
    return args


@torch.inference_mode()
def collect_statistics(model, layers, loader, device, classes, channels_last, sample_size, seed):
    rng = np.random.default_rng(seed)
    statistics = {
        name: LayerStatistics(layer, len(loader.dataset), classes, sample_size, rng)
        for name, layer in layers.items()
    }
    class_counts = np.zeros(classes, dtype=np.int64)
    correct = total = 0
    try:
        for images, labels in tqdm(loader, desc="Collecting dendritic responses"):
            for stat in statistics.values():
                stat.labels = labels.cpu()
            class_counts += np.bincount(labels.numpy(), minlength=classes)
            images = images.to(device, non_blocking=True)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            predictions = model(images).argmax(dim=1).cpu()
            correct += predictions.eq(labels).sum().item()
            total += labels.numel()
    finally:
        for stat in statistics.values():
            stat.close()
    summaries = {name: stat.summary() for name, stat in statistics.items()}
    class_gate_means = {}
    for name, stat in statistics.items():
        sums = stat.class_gate_sum.numpy()
        class_gate_means[name] = np.divide(
            sums, class_counts[:, None], out=np.full_like(sums, np.nan), where=class_counts[:, None] > 0,
        )
    return summaries, class_gate_means, class_counts, 100 * correct / total


@torch.inference_mode()
def evaluate_accuracy(model, loader, device, channels_last, label):
    correct = total = 0
    for images, labels in tqdm(loader, desc=label, leave=False):
        images = images.to(device, non_blocking=True)
        if channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        correct += model(images).argmax(dim=1).cpu().eq(labels).sum().item()
        total += labels.numel()
    return 100 * correct / total


@torch.inference_mode()
def threshold_interventions(model, layers, loader, device, channels_last, baseline, seed):
    original = {name: layer.soma_theta.detach().clone() for name, layer in layers.items()}
    stages = sorted({name.split(".")[0] for name in layers})
    conditions = [("All zero", tuple(layers))]
    conditions.extend(
        (f"Stage {stage.removeprefix('layer')} zero", tuple(name for name in layers if name.startswith(stage + ".")))
        for stage in stages
    )
    generator = torch.Generator().manual_seed(seed)
    results = [{"intervention": "Learned", "top1": baseline, "delta_pp": 0.0}]
    try:
        for label, targets in conditions:
            for name, layer in layers.items():
                layer.soma_theta.copy_(original[name])
            for name in targets:
                layers[name].soma_theta.zero_()
            score = evaluate_accuracy(model, loader, device, channels_last, label)
            results.append({"intervention": label, "top1": score, "delta_pp": score - baseline})
        for name, layer in layers.items():
            order = torch.randperm(original[name].numel(), generator=generator).to(original[name].device)
            layer.soma_theta.copy_(original[name][order])
        score = evaluate_accuracy(model, loader, device, channels_last, "Within-layer permutation")
        results.append({"intervention": "Permuted", "top1": score, "delta_pp": score - baseline})
    finally:
        for name, layer in layers.items():
            layer.soma_theta.copy_(original[name])
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def layer_label(name):
    stage, block, operator = name.split(".")[:3]
    return f"S{stage.removeprefix('layer')} B{int(block) + 1} C{operator.removeprefix('conv')}"


def plot_thresholds(summaries, output):
    figure, axis = plt.subplots(figsize=(12, 4.5), layout="constrained")
    boxes = axis.boxplot([row["theta"] for row in summaries.values()], patch_artist=True,
                         flierprops={"markersize": 2, "alpha": 0.4})
    colors = ("#4477AA", "#228833", "#CCBB44", "#AA3377")
    for name, box in zip(summaries, boxes["boxes"]):
        stage = int(name.split(".")[0].removeprefix("layer"))
        box.set_facecolor(colors[stage - 1])
        box.set_alpha(0.55)
    axis.axhline(0, color="gray", linestyle="--", linewidth=1)
    axis.set_xticks(np.arange(1, len(summaries) + 1), [layer_label(name) for name in summaries], rotation=45)
    axis.set_ylabel("Learned threshold (θ)")
    axis.set_title("Somatic thresholds by operator")
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, output, "A_thresholds")


def plot_responses(summaries, output):
    rows = math.ceil(len(summaries) / 4)
    figure, axes = plt.subplots(rows, 4, figsize=(15, 3 * rows), squeeze=False)
    for axis, (name, stats) in zip(axes.flat, summaries.items()):
        order = np.argsort(stats["theta"])
        channel = np.arange(len(order))
        axis.fill_between(channel, stats["V_q05"][order], stats["V_q95"][order], color="#4477AA",
                          alpha=0.15, label="5–95%")
        axis.fill_between(channel, stats["V_q25"][order], stats["V_q75"][order], color="#4477AA",
                          alpha=0.4, label="25–75%")
        axis.plot(channel, stats["V_q50"][order], color="#335588", linewidth=0.9, label="Median response")
        axis.plot(channel, stats["theta"][order], color="#BB4422", linewidth=1.2, label="Threshold")
        axis.set_title(layer_label(name), fontsize=10)
        axis.set_xlabel("Channels sorted by θ", fontsize=8)
        axis.set_ylabel("V", fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.15)
    for axis in list(axes.flat)[len(summaries):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.suptitle("Dendritic response distributions and learned thresholds", fontsize=14)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4)
    figure.subplots_adjust(top=0.88, bottom=0.07, hspace=0.65, wspace=0.45)
    save_figure(figure, output, "B_responses")


def plot_class_gates(class_gate_means, output):
    stages = sorted({name.split(".")[0] for name in class_gate_means})
    figure, axes = plt.subplots(1, len(stages), figsize=(4.3 * len(stages), 6), squeeze=False,
                                layout="constrained")
    for axis, stage in zip(axes.flat, stages):
        names = [name for name in class_gate_means if name.startswith(stage + ".")]
        matrices = [class_gate_means[name] for name in names]
        image = axis.imshow(np.concatenate(matrices, axis=1), aspect="auto", interpolation="nearest",
                            cmap="viridis", vmin=0, vmax=1)
        boundaries = np.cumsum([0] + [matrix.shape[1] for matrix in matrices])
        for boundary in boundaries[1:-1]:
            axis.axvline(boundary - 0.5, color="white", linewidth=0.5)
        axis.set_xticks((boundaries[:-1] + boundaries[1:] - 1) / 2, [layer_label(name)[3:] for name in names],
                        rotation=45, fontsize=8)
        axis.set_title(f"Stage {stage.removeprefix('layer')}")
        axis.set_ylabel("Class index")
        axis.set_xlabel("Operator channels")
    figure.colorbar(image, ax=list(axes.flat), label="Mean gate coefficient", shrink=0.8)
    figure.suptitle("Class-dependent somatic gating")
    save_figure(figure, output, "C_class_gates")


def plot_interventions(results, output, split):
    figure, axis = plt.subplots(figsize=(11, 4.5), layout="constrained")
    deltas = [row["delta_pp"] for row in results]
    bars = axis.bar([row["intervention"] for row in results], deltas,
                    color=["#4477AA"] + ["#DD8866" if value < 0 else "#228833" for value in deltas[1:]])
    axis.bar_label(bars, labels=[f"{row['top1']:.2f}%\n({row['delta_pp']:+.2f} pp)" for row in results],
                   padding=3, fontsize=9)
    axis.axhline(0, color="#4477AA", linestyle="--", linewidth=1)
    span = max(max(deltas) - min(deltas), 0.2)
    axis.set_ylim(min(deltas) - 0.25 * span, max(deltas) + 0.25 * span)
    axis.set_ylabel("Change in Top-1 (percentage points)")
    axis.set_title(f"Threshold interventions on {split} (learned baseline {results[0]['top1']:.2f}%)")
    axis.tick_params(axis="x", labelrotation=30)
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, output, "D_threshold_interventions")


def main(argv=None):
    args = parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; enable a GPU or pass --device cpu.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    dataset_name = config["dataset"]
    spec = DATASETS[dataset_name]
    variant = config.get("variant") or config["model"]
    recipe = RECIPES[config.get("recipe", spec.recipe)]
    device = torch.device(args.device)
    model = MODELS[variant].build(spec.num_classes, cifar=spec.small_image_stem).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    channels_last = recipe.channels_last and device.type == "cuda"
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, NeCOConv2d)}
    if not layers or any(
        not name.startswith(tuple(f"layer{stage}." for stage in range(1, 5)))
        or layer.disable_soma_gate or not isinstance(layer.soma_gate, nn.Sigmoid)
        for name, layer in layers.items()
    ):
        raise ValueError("Use a NeCO-ResNet checkpoint with enabled sigmoid somatic gates.")

    loader_args = argparse.Namespace(
        dataset=dataset_name, data_root=args.data_root or config.get("data_root", "data"),
        image_size=config.get("image_size", spec.image_size), split_seed=config.get("split_seed", 42),
        seed=config.get("seed", 42), batch_size=args.batch_size or config.get("batch_size", recipe.batch_size),
        workers=args.workers if args.workers is not None else config.get("workers", 4), device=args.device,
    )
    _, validation, test = build_loaders(loader_args)
    loader = validation if args.split == "val" else test
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summaries, class_gate_means, counts, baseline = collect_statistics(
        model, layers, loader, device, spec.num_classes, channels_last, args.samples_per_channel, args.analysis_seed,
    )
    rows = [
        {"layer": name, "channel": channel, **{key: value[channel] for key, value in stats.items()}}
        for name, stats in summaries.items() for channel in range(len(stats["theta"]))
    ]
    write_csv(output / "channel_statistics.csv", rows)
    np.savez_compressed(output / "class_gate_means.npz", class_counts=counts, **class_gate_means)
    plot_thresholds(summaries, output)
    plot_responses(summaries, output)
    plot_class_gates(class_gate_means, output)
    results = threshold_interventions(model, layers, loader, device, channels_last, baseline, args.analysis_seed)
    write_csv(output / "threshold_interventions.csv", results)
    plot_interventions(results, output, args.split)
    summary = {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint.get("epoch"), "config": config,
        "split": args.split, "images": len(loader.dataset), "operators": len(layers),
        "thresholds": len(rows), "samples_per_channel": args.samples_per_channel,
        "analysis_seed": args.analysis_seed, "interventions": results,
    }
    (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Analyzed {len(layers)} operators and {len(rows)} thresholds; results saved to {output}")
    for result in results:
        print(f"{result['intervention']}: {result['top1']:.2f}% ({result['delta_pp']:+.2f} pp)")


if __name__ == "__main__":
    main()
