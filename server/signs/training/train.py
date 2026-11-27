import argparse
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from server.signs.classes import NAMES
from server.signs.model import SignNet
from server.signs.training import backgrounds, textures
from server.signs.training.compose import Composer
from server.signs.training.config import DEFAULT_PATH, load_config
from server.signs.training.dataset import SignSamples
from server.signs.training.evaluate import predict, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_PATH))
    config = load_config(Path(ap.parse_args().config))
    torch.manual_seed(config.seed)
    images, labels = textures.load(Path(config.texture_dir), config.sign_cache_px)
    if len(images) == 0:
        sys.exit(f"no sign pictures in {config.texture_dir}: the sub folders 20, 30, 40, children and stop must be in it")
    print(f"{len(images)} sign pictures: " + ", ".join(f"{NAMES[c]} {int((labels == c).sum())}" for c in sorted(set(labels.tolist()))))
    train_back, val_back = backgrounds.load(Path(config.background_dir), config.input_px, config.validation_share)
    print(f"{len(train_back)} background crops for training, {len(val_back)} for validation")
    train_loader = DataLoader(SignSamples(Composer(images, labels, train_back, config), config.samples_per_epoch, config.seed, False),
                              batch_size=config.batch_size)
    val_loader = DataLoader(SignSamples(Composer(images, labels, val_back, config), config.validation_samples, config.seed, True),
                            batch_size=config.batch_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SignNet(len(NAMES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.learning_rate, total_steps=config.epochs * len(train_loader))
    loss_function = nn.CrossEntropyLoss()
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best, best_summary = -1.0, ""
    print(f"training on {device}")
    for epoch in range(config.epochs):
        started = time.time()
        model.train()
        total = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_function(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(labels)
        predicted, truth = predict(model, val_loader, device)
        accuracy = float((predicted == truth).mean())
        print(f"epoch {epoch + 1}/{config.epochs}: loss {total / config.samples_per_epoch:.3f}, validation right {100.0 * accuracy:.1f}%, {time.time() - started:.0f} s")
        if accuracy > best:
            best, best_summary = accuracy, summary(predicted, truth)
            torch.save({"state": model.state_dict(), "input_px": config.input_px, "names": NAMES}, out / "signs.pt")
    print(f"\nthe best model ({100.0 * best:.1f}% right) is saved in {out / 'signs.pt'}:")
    print(best_summary)


if __name__ == "__main__":
    main()