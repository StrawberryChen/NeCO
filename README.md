# NeCO

NeCO is a PyTorch feature operator based on DendriteNet10. It projects an input into synaptic responses, maps them onto candidate dendritic paths, integrates each path spatially, and applies a learned somatic gate.

## Local development

Open this folder as a new PyCharm project. Select the project interpreter at `.venv/bin/python` on macOS or Linux.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -e '.[experiments,wandb,analysis]'
    python -m unittest discover -s tests -v

The core operator requires PyTorch. Use a PyTorch and torchvision build suitable for your training hardware.

## Replace a convolution

    from torchvision.models import resnet18
    from neco import replace_conv2d

    model = resnet18(weights=None, num_classes=10)
    replaced = replace_conv2d(model, ("layer2.0.conv1", "layer2.0.conv2"), hidden_ratio=2.0)
    print(replaced)

The replacement retains the convolution's channels, kernel size, stride, padding, dilation, and padding mode. Targets are explicit dotted paths to dense `nn.Conv2d` layers. Replacement initializes fresh NeCO weights. Apply it before creating the optimizer.

## Train a model

Use one entry point to choose the model, dataset, and training settings.

    python -m neco.train --model neco-resnet18 --dataset flowers102 --epochs 200 --amp

Without model or dataset flags, the command selects NeCO-ResNet18 on Flowers102. This model uses standard ResNet18 with the 16 residual-branch convolutions replaced by NeCO. Each dataset selects the classification head, input size, stem, and default training recipe. Pass `--recipe` to select a different recipe, and `--batch-size`, `--eval-every`, `--image-size`, or `--seed` to set experiment parameters.

### Datasets

| `--dataset` | Classes | Input | Train / validation / test | Default recipe | Batch size |
| --- | ---: | --- | --- | --- | ---: |
| `cifar10` | 10 | 32×32 | 45,000 / 5,000 / 10,000 | `cifar-sgd` | 128 |
| `cifar100` | 100 | 32×32 | 45,000 / 5,000 / 10,000 | `cifar-adamw` | 128 |
| `imagenet1k` | 1,000 | 224×224 | 1,281,167 / 50,000 / official val reused | `imagenet-adamw` | 32 |
| `flowers102` | 102 | 224×224 | 1,020 / 1,020 / 6,149 | `flowers-adamw` | 32 |
| `fgvc-aircraft` | 100 | 224×224 | Official train / val / test (10,000 total) | `flowers-adamw` | 32 |
| `dtd` | 47 | 224×224 | 1,880 / 1,880 / 1,880 | `flowers-adamw` | 32 |
| `food101` | 101 | 224×224 | 68,175 / 7,575 / 25,250 | `flowers-adamw` | 32 |
| `stanford-cars` | 196 | 224×224 | 7,329 / 815 / 8,041 | `flowers-adamw` | 32 |
| `stanford-dogs` | 120 | 224×224 | 10,800 / 1,200 / 8,580 | `flowers-adamw` | 32 |

CIFAR-10/100 use stratified validation holdouts with the CIFAR stem. CIFAR-100 follows the earlier normalized CIFAR-100 training protocol. Flowers102, FGVC-Aircraft (variant labels), and DTD (official partition 1) use their official splits. Food101 uses a seeded 90/10 holdout of its official training split and the official test split. Stanford Cars and Stanford Dogs hold out 10% of the official training split by stratified sampling and retain the official test split. They use the [Stanford Cars](https://huggingface.co/datasets/tanganke/stanford_cars) and [Stanford Dogs](https://huggingface.co/datasets/RMASD/stanford-dogs) mirrors on Hugging Face, respectively, with the `datasets` package included in the experiments extra. `--split-seed` defaults to 42 and controls the holdouts independently of model initialization. The 224×224 datasets share ImageNet normalization, training augmentation, and evaluation preprocessing. Downloads are cached under `--data-root`.

ImageNet-1K uses the full official training split, the 1,000-class classification head, and the ImageNet stem. Its official labeled validation split is used for periodic evaluation and the reported final-epoch result (stored under `test` in the shared runner). Obtain the dataset from [ImageNet](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) and set `--data-root` to a directory containing `train/` and `val/`, each with the same 1,000 WordNet class folders. The loader verifies the official image counts and 50 validation images per class. It also accepts the original `ILSVRC2012_img_train.tar`, `ILSVRC2012_img_val.tar`, and `ILSVRC2012_devkit_t12.tar.gz` in the root and delegates extraction to torchvision (install `scipy` if needed). Allow sufficient storage for both the archives and extracted files. The dataset is not downloaded automatically.

    python -m neco.train \
        --dataset imagenet1k \
        --data-root /path/to/imagenet \
        --model neco-resnet18-original-init-linear-dendrites-fused-width2 \
        --output-dir /path/to/persistent/runs \
        --epochs 100 --eval-every 5 --batch-size 32 --amp --resume

Add `--preflight-batches 100` to the same command to run a short training and validation check with the real model and data. It reports losses, sampled training throughput, and peak reserved CUDA memory without creating a training run. Remove the flag for the full experiment. A preflight measures the chosen machine and data path. The first epoch in the full run provides an estimate based on the entire training split.

### Training recipes

| Recipe | Optimizer | Learning rate | Schedule | Test checkpoint |
| --- | --- | ---: | --- | --- |
| `cifar-sgd` | SGD | 0.1 | Drops after 100, 150, 180 epochs | Final epoch |
| `cifar-adamw` | AdamW | 0.0005 | 5-epoch warmup, cosine decay to 0.000001 | Best validation Top-1 |
| `flowers-adamw` | AdamW | 0.0005 | 5-epoch warmup, cosine decay to 0.000001 | Best validation Top-1 |
| `imagenet-adamw` | AdamW | 0.0005 | 5-epoch warmup, cosine decay to 0.000001 | Final epoch |

The default is 200 epochs with validation every five epochs. The AdamW recipes use weight decay 0.05 and gradient clipping at 1.0.

For a local CPU run, pass `--device cpu --epochs 1`. The default device is CUDA. Run `python -m neco.train --help` to see registered models, datasets, and recipes.

Use `--model neco-resnet18-no-block-relu` to remove the ReLU after the first batch normalization and the ReLU after residual addition in each ResNet18 block. With the same seed, both variants start from identical model weights.

For the initialization comparison, run `neco-resnet18-no-block-relu` and `neco-resnet18-original-init` at the same seed. The latter constructs the same model and loads the fresh initial state of DendriteNet10 before training.

Use `--model resnet18-original-init` to compare standard ResNet18 with the original-initialization NeCO variants at the same seed. The two architectures share the initial state of the stem, batch normalization layers, projection shortcuts, and classifier. ResNet18 uses its usual initialization for the dense convolutions in its residual branches and retains its block ReLUs.

Use `--model bsconv-u-resnet18` to train the official BSConv-U ResNet18 with the shared training recipe. Install the optional dependency with `python -m pip install -e '.[bsconv]'`. The factory uses the official model's initialization, input batch normalization, 7×7 stem, and block ReLUs.

Use `--model neco-resnet18-original-init-dendrite-leaky-relu` to test whether negative dendritic candidates should reach spatial integration. Compare it with `neco-resnet18-original-init` at the same seed. The ablation uses Leaky ReLU with a fixed negative slope of 0.1 on the dendritic candidates and retains ReLU on the synaptic projection.

Compare `--model neco-resnet18-original-init-no-synapse-relu` with `--model neco-resnet18-original-init-dendrite-leaky-relu` at the same seed to isolate the first activation. The two learned projections, dendritic Leaky ReLU, and somatic gate are present in both variants. The ablation passes the synaptic projection through an identity before the second projection.

Use `--model neco-resnet18-original-init-linear-dendrites` to remove the dendritic Leaky ReLU from `neco-resnet18-original-init-no-synapse-relu`. Use `--model neco-resnet18-original-init-linear-dendrites-no-gate` to additionally bypass the somatic gate and return the spatially integrated response directly. Both variants retain both learned projections and the same seeded initial state as the comparison model.

Compare `--model neco-resnet18-original-init-linear-dendrites-silu` with `--model neco-resnet18-original-init-linear-dendrites` at the same seed to isolate the learned somatic thresholds. The SiLU control keeps the gate and freezes each threshold at its initial value of zero. Both internal activation stages remain identities.

Compare `--model neco-resnet18-original-init-linear-dendrites-softmax` with `--model neco-resnet18-original-init-linear-dendrites` at the same seed to test channel-wise softmax gating. Both variants use the same learnable per-channel shifts and multiply the gate by the spatially integrated response. The softmax weights sum to one across channels at each spatial position.

Compare `--model neco-resnet18-original-init-linear-dendrites-softmax-block-relu` with `--model neco-resnet18-original-init-linear-dendrites-softmax` at the same seed to test the ResNet18 block ReLUs with softmax gating. This restores ReLU after the first batch normalization and after residual addition in each block.

Compare `--model neco-resnet18-original-init-linear-dendrites-fused` with `--model neco-resnet18-original-init-linear-dendrites` at the same seed to isolate training with one projection versus two. The fused model composes the two initial affine maps before training and keeps the trainable somatic gate. The models start with the same effective mapping up to floating-point rounding.

The fused width variants `neco-resnet18-original-init-linear-dendrites-fused-width1.5` and `neco-resnet18-original-init-linear-dendrites-fused-width2` scale the four residual stages to 96/192/384/768 or 128/256/512/1024 channels. Both retain the 64-channel stem, two blocks per stage, fused initialization and trainable somatic thresholds. On FGVC-Aircraft they contain 3,300,708 and 5,786,276 parameters, respectively.

For CIFAR, the `cifar-resnet20` baseline and the following fused NeCO models use a 16-channel, stride-one stem, three stages with three residual blocks each, and the default dataset training recipe. The stem, input normalization, shortcut projections and classifier follow the same layout across these models. NeCO replaces the 18 residual-branch convolutions, uses fused initialization with learnable thresholds, and omits the block ReLUs as in the fused ResNet18 model.

| `--model` | Stage channels | CIFAR100 parameters |
| --- | --- | ---: |
| `cifar-resnet20` | 16 / 32 / 64 | 278,330 |
| `neco-cifar-resnet20-fused` | 16 / 32 / 64 | 48,154 |
| `neco-cifar-resnet20-fused-width1.5` | 24 / 48 / 96 | 96,378 |
| `neco-cifar-resnet20-fused-width2` | 32 / 64 / 128 | 160,314 |
| `neco-cifar-resnet20-fused-width2.7` | 43 / 86 / 172 | 274,351 |

## Run a comparison

| Experiment | Variants |
| --- | --- |
| `resnet18-replacement` | Standard ResNet18 and ResNet18 with 16 residual-branch convolutions replaced by NeCO |
| `neconet18-ablation` | Original NeCONet18 with ReLU or sigmoid, each with and without somatic gating |
| `mobilenetv1` | MobileNetV1, BSConv-U MobileNetV1, and MobileNetV1 with whole units replaced by NeCO (`hidden_ratio=0.5`) |
| `neco-width` | Fused NeCO-ResNet18 at 1×, 1.5×, and 2× residual-stage width |

    python -m neco.train --dataset cifar10 --experiment resnet18-replacement
    python -m neco.train --dataset flowers102 --experiment neconet18-ablation --amp
    python -m neco.train --dataset flowers102 --experiment mobilenetv1 --amp
    python -m neco.train --dataset fgvc-aircraft --experiment neco-width --amp --wandb-mode online

Each run saves epoch logs, its checkpoint, and results used in the suite's CSV summary. Pass `--wandb-mode online` to log to W&B or `--variant VARIANT` to run one member of a comparison. By default, W&B uses a separate project for each dataset (`neco-vision-flowers102`, `neco-vision-fgvc-aircraft`, and so on). Pass `--project NAME` to override the destination explicitly.

On Colab, mount Google Drive once in a notebook cell:

    from google.colab import drive
    drive.mount("/content/drive")

Training then defaults to `/content/drive/MyDrive/NeCO/runs`, including checkpoints, histories, and result files. Local runs default to `runs`. An explicit `--output-dir` overrides either destination. Dataset downloads still use `--data-root`.

For long experiments, pass `--resume` from the first launch. The runner atomically updates `latest.pth` after every completed epoch with model and optimizer weights, AMP scaler, epoch history, best validation state, random generator states, and the W&B run ID. After an interruption, mount Drive, prepare the same dataset path, and rerun the same command (including the original total `--epochs` and `--resume`). The unfinished epoch is repeated and training continues with the original learning-rate schedule. Online W&B logging resumes the same run. The standard `best.pth` or `final.pth` remains available for evaluation.

To regenerate local test metrics for a completed run, pass `--evaluate-checkpoint` and the saved `best.pth` or `final.pth` path. The command reads the configuration and validation history from the run directory and evaluates the saved weights.

## Analyze trained NeCO operators

Install the analysis extra and pass a saved checkpoint to the standalone analysis entry point:

    python -m pip install -e '.[experiments,analysis]'
    python -m neco.analyze --checkpoint path/to/best.pth --device cuda

The script reconstructs the model and data split from the checkpoint configuration. It uses the validation split by default, with `--split test` available for evaluation on the official test split. The batch size, data cache, and output directory can be overridden with `--batch-size`, `--data-root`, and `--output-dir`. Each operator's moments and fractions are accumulated across all examples and spatial positions. Response quantiles use up to 2,048 positions per channel, sampled reproducibly across the split (`--samples-per-channel`). The class heatmap uses the average gate coefficient over the spatial positions of each image, then averages over images of each class. Threshold interventions evaluate the same trained weights with all thresholds set to zero, thresholds set to zero in each stage, or thresholds permuted within each operator.

Outputs default to `analysis/val` next to the checkpoint:

- `A_thresholds.png/.pdf` shows the threshold distribution for every operator.
- `B_responses.png/.pdf` shows the per-channel dendritic response quantiles and thresholds.
- `C_class_gates.png/.pdf` shows class-conditional mean gate coefficients in all four stages.
- `D_threshold_interventions.png/.pdf` shows the accuracy changes under the threshold interventions.
- `channel_statistics.csv`, `class_gate_means.npz`, `threshold_interventions.csv`, and `analysis_summary.json` contain the numerical results and analysis configuration.

## Probe frozen representations

In Colab, mount Google Drive, sign in to W&B, and run from the repository root:

    python -m pip install -e '.[experiments,analysis,wandb]' scipy
    python -m neco.probe --dataset flowers102 stanford-cars --wandb-mode online

The runner finds `best.pth` for standard ResNet18/34 and fused NeCO variants, including the fixed-zero SiLU control when present. It searches `MyDrive/NeCO/runs` and `MyDrive/neco_tnnls/runs` in Colab, or `runs` locally. Use `--runs-dir ROOT1 ROOT2` for custom roots or `--checkpoint PATH1 PATH2` to select specific files. It uses the original splits and deterministic evaluation crops on all splits. If a neighboring `result.json` exists, the original head's test accuracy is checked against it.

Each probe uses global average pooling. It standardizes channels with training statistics and fits a multiclass ridge classifier on training labels. Validation top-1 selects the penalty. The scatter ratio uses unit-normalized test features and is the sample-weighted between-class scatter divided by within-class scatter. Gate comparisons use the same operator's integrated response and gated output before batch normalization and residual addition.

Outputs go to `MyDrive/NeCO/probes/<dataset>` in Colab, or `probes/<dataset>` locally. Use `--output-dir` to override. Rerunning the command reuses completed reports for matching checkpoints. Use `--force` to recompute.

- `stages.csv` and `stages.png/.pdf` compare the four residual stage outputs.
- `gates.csv` and `gates.png/.pdf` compare each NeCO operator before and after gating. Positive deltas indicate higher probe accuracy after gating.
- Each model directory contains `report.json` and `probes.csv` with individual probe scores, scatter statistics, and selected penalties.

To plot the distributions for an existing comparison, use its original output directory:

    python -m neco.probe --dataset stanford-cars --output-dir /content/drive/MyDrive/NeCO/probes/resnet34 --distribution-only

This mode reads the saved reports, verifies each checkpoint hash and extracts only the four stage outputs on the test split. It saves `feature_distances.csv` and `feature_distributions.png/.pdf` alongside the original results. The upper row shows squared distances from each image's class center to the global mean, weighted by class size. The lower row shows squared distances of individual images to their class centers. Both rows show empirical cumulative distributions using unit-normalized pooled features. The means correspond to the two scatter terms in `stages.csv`.

## Source layout

- `src/neco/layers.py` and `src/neco/replace.py` contain the operator and replacement function.
- Register a model factory in `MODELS` in `src/neco/models.py`. It accepts a class count and a small-image stem flag.
- Register the dataset loader and class count in `DATASETS` in `src/neco/data.py`.
- Add a training policy in `RECIPES` in `src/neco/recipes.py`. The shared runner is `src/neco/train.py`.
- `src/neco/analyze.py` provides checkpoint-based analysis of NeCO-ResNet models with sigmoid gates.
