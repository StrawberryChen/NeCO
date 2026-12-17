# NeCO

NeCO is a PyTorch feature operator based on DendriteNet10. It projects an input into synaptic responses, maps them onto candidate dendritic paths, integrates each path spatially, and applies a learned somatic gate.

## Local development

Open this folder as a new PyCharm project. Select the project interpreter at `.venv/bin/python` on macOS or Linux.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -e '.[experiments,wandb]'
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

Without model or dataset flags, the command selects NeCO-ResNet18 on Flowers102. This model uses standard ResNet18 with the 16 residual-branch convolutions replaced by NeCO. Flowers102 supplies the 102-class head and the 224×224 input size. Each dataset has a default training recipe. Pass `--recipe` to select a different one, and `--batch-size`, `--eval-every`, `--image-size`, or `--seed` to set experiment parameters. CIFAR-10 uses its native 32×32 input size.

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

## Run a comparison

| Experiment | Variants |
| --- | --- |
| `resnet18-replacement` | Standard ResNet18 and ResNet18 with 16 residual-branch convolutions replaced by NeCO |
| `neconet18-ablation` | Original NeCONet18 with ReLU or sigmoid, each with and without somatic gating |
| `mobilenetv1` | MobileNetV1, BSConv-U MobileNetV1, and MobileNetV1 with whole units replaced by NeCO (`hidden_ratio=0.5`) |

    python -m neco.train --dataset cifar10 --experiment resnet18-replacement
    python -m neco.train --dataset flowers102 --experiment neconet18-ablation --amp
    python -m neco.train --dataset flowers102 --experiment mobilenetv1 --amp

CIFAR-10 uses a seeded, stratified 45,000/5,000 training/validation split, SGD, and learning-rate drops after epochs 100, 150, and 180. Flowers102 uses the official splits, 224×224 inputs, AdamW, five warmup epochs, and cosine decay. Both recipes default to 200 epochs with validation every five. CIFAR-10 tests the last checkpoint. Flowers102 tests the checkpoint with the highest validation Top-1 accuracy.

Each run saves epoch logs, its checkpoint, and results used in the suite's CSV summary. Pass `--wandb-mode online` to log to W&B or `--variant VARIANT` to run one member of a comparison.

To regenerate local test metrics for a completed run, pass `--evaluate-checkpoint` and the saved `best.pth` or `final.pth` path. The command reads the configuration and validation history from the run directory and evaluates the saved weights.

## Source layout

- `src/neco/layers.py` and `src/neco/replace.py` contain the operator and replacement function.
- Register a model factory in `MODELS` in `src/neco/models.py`. It accepts a class count and a small-image stem flag.
- Register the dataset loader and class count in `DATASETS` in `src/neco/data.py`.
- Add a training policy in `RECIPES` in `src/neco/recipes.py`. The shared runner is `src/neco/train.py`.
