"""Training policies that can be selected independently of the model."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TrainingRecipe:
    optimizer: str
    batch_size: int
    lr: float
    weight_decay: float
    best_checkpoint: bool
    momentum: float = 0.0
    milestones: tuple = ()
    warmup_epochs: int = 0
    min_lr: float = 0.0
    grad_clip: float = 0.0
    channels_last: bool = False

    def build_optimizer(self, model):
        if self.optimizer == "sgd":
            return torch.optim.SGD(model.parameters(), lr=self.lr, momentum=self.momentum,
                                   weight_decay=self.weight_decay)
        if self.optimizer == "adamw":
            return torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        raise ValueError(f"Unsupported optimizer: {self.optimizer}")

    def learning_rate(self, epoch, epochs):
        if self.milestones:
            return self.lr * 0.1 ** sum(epoch > milestone for milestone in self.milestones)
        if epoch <= self.warmup_epochs:
            return self.lr * epoch / self.warmup_epochs
        progress = (epoch - 1 - self.warmup_epochs) / max(1, epochs - self.warmup_epochs)
        return self.min_lr + (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2


RECIPES = {
    "cifar-sgd": TrainingRecipe(
        optimizer="sgd", batch_size=128, lr=0.1, weight_decay=1e-4, best_checkpoint=False,
        momentum=0.9, milestones=(100, 150, 180),
    ),
    "cifar-adamw": TrainingRecipe(
        optimizer="adamw", batch_size=128, lr=5e-4, weight_decay=0.05, best_checkpoint=True,
        warmup_epochs=5, min_lr=1e-6, grad_clip=1.0, channels_last=True,
    ),
    "flowers-adamw": TrainingRecipe(
        optimizer="adamw", batch_size=32, lr=5e-4, weight_decay=0.05, best_checkpoint=True,
        warmup_epochs=5, min_lr=1e-6, grad_clip=1.0, channels_last=True,
    ),
    "imagenet-adamw": TrainingRecipe(
        optimizer="adamw", batch_size=32, lr=5e-4, weight_decay=0.05, best_checkpoint=False,
        warmup_epochs=5, min_lr=1e-6, grad_clip=1.0, channels_last=True,
    ),
}
