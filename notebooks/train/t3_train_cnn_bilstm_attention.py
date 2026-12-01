import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from t3_cnn_bilstm_attention import CNNBiLSTMSeq2Seq


class OrandDataset(Dataset):
    def __init__(self, folder):
        self.images = np.load(folder / "images.npy", mmap_mode="r")
        self.inputs = np.load(folder / "decoder_inputs.npy")
        self.targets = np.load(folder / "decoder_targets.npy")
        if not len(self.images) or len(self.images) != len(self.inputs) or self.inputs.shape != self.targets.shape:
            raise ValueError(f"Empty or inconsistent arrays in {folder}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index].copy()).permute(2, 0, 1)
        return image, self.inputs[index], self.targets[index]


def levenshtein(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(prediction, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (expected != actual),
            ))
        previous = current
    return previous[-1]


def decode(tokens, digits, eos):
    result = []
    for token in tokens:
        if token == eos:
            break
        if token in digits:
            result.append(digits[token])
    return "".join(result)


def sequence_metrics(references, predictions):
    exact = 0
    edits = 0
    characters = 0
    normalized_edits = 0.0
    absolute_errors = 0.0
    squared_errors = 0.0
    for reference, prediction in zip(references, predictions):
        distance = levenshtein(reference, prediction)
        exact += reference == prediction
        edits += distance
        characters += len(reference)
        normalized_edits += distance / max(len(reference), len(prediction), 1)
        # Numerical error
        actual_value = int(reference)
        predicted_value = int(prediction) if prediction else 0

        error = actual_value - predicted_value

        absolute_errors += abs(error)
        squared_errors += error ** 2

    n = len(references)
    return {
        "ema": exact / len(references),
        "cer": edits / characters,
        "anld": normalized_edits / len(references),
        "mae": absolute_errors / n,
        "rmse": (squared_errors / n) ** 0.5,
    }


def train_epoch(model, loader, optimizer, criterion, device, pad):
    model.train()
    loss_sum = 0.0
    token_count = 0
    for images, inputs, targets in loader:
        images = images.to(device, dtype=torch.float32).div_(255.0)
        inputs = inputs.to(device, dtype=torch.long)
        targets = targets.to(device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images, inputs)
        count = targets.ne(pad).sum()
        loss = criterion(logits.flatten(0, 1), targets.flatten()) / count
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += (loss.detach() * count).item()
        token_count += count.item()
    return loss_sum / token_count


@torch.inference_mode()
def evaluate(model, loader, device, config):
    model.eval()
    digits = {index: char for char, index in config["char_to_idx"].items()
              if char in "0123456789"}
    eos = config["EOS"]
    references, predictions = [], []
    for images, _, targets in loader:
        images = images.to(device, dtype=torch.float32).div_(255.0)
        generated = model.generate(
            images, config["SOS"], eos, config["PAD"], config["sequence_length"]
        )
        references.extend(decode(row, digits, eos) for row in targets.tolist())
        predictions.extend(decode(row, digits, eos) for row in generated.tolist())
    return sequence_metrics(references, predictions)


def main():
    parser = argparse.ArgumentParser(description="Train CNN-BiLSTM encoder and LSTM decoder on ORAND-CAR.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/orand_car"),
                        help="Directory exported by t3_orand_preprocess.py")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.lr <= 0:
        parser.error("epochs, batch-size, patience and lr must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    attention = not args.no_attention
    variant = "no_attention" if args.no_attention else "attention"
    data_mode = "arrays"
    output_dir = args.output_dir or Path("outputs/cnn_bilstm_seq2seq") / data_mode / variant / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    required_files = [args.data_dir / "config.json"]
    required_files += [
        args.data_dir / split / filename
        for split in ("train", "val", "test")
        for filename in ("images.npy", "decoder_inputs.npy", "decoder_targets.npy")
    ]
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run t3_orand_preprocess.py first. Missing files: "
            + ", ".join(map(str, missing))
        )

    config = json.loads((args.data_dir / "config.json").read_text(encoding="utf-8"))
    datasets = {split: OrandDataset(args.data_dir / split)
                for split in ("train", "val", "test")}

    loaders = {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",generator=torch.Generator().manual_seed(args.seed))
        for split, dataset in datasets.items()
    }

    pad = config["PAD"]
    model_kwargs = dict(vocab_size=config["vocab_size"], pad=pad, attention=attention)
    model = CNNBiLSTMSeq2Seq(**model_kwargs).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=pad, reduction="sum")

    checkpoint_path = output_dir / "best_model.pt"
    best_rank = None
    best_epoch = 0
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_ema", "val_cer", "val_anld", "val_mae", "val_rmse"])
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, loaders["train"], optimizer, criterion, device, pad)
            val = evaluate(model, loaders["val"], device, config)
            writer.writerow([epoch, loss, val["ema"], val["cer"], val["anld"], val["mae"], val["rmse"]])
            file.flush()
            print(f"Epoch {epoch:02d} | loss {loss:.4f} | "
                  f"val EMA {val['ema']:.2%} | CER {val['cer']:.2%} | ANLD {val['anld']:.2%} | MAE {val['mae']:.2f} | RMSE {val['rmse']:.2f}")

            rank = (val["ema"], -val["cer"])
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_epoch = epoch
                torch.save({
                    "model_state": model.state_dict(),
                    "model_kwargs": model_kwargs,
                    "config": config,
                    "epoch": epoch,
                    "validation": val,
                }, checkpoint_path)
            if epoch - best_epoch >= args.patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test = evaluate(model, loaders["test"], device, config)
    result = {"best_epoch": best_epoch, "seed": args.seed, "attention": attention,
              "validation": checkpoint["validation"], "test": test}
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Test | EMA {test['ema']:.2%} | CER {test['cer']:.2%} | ANLD {test['anld']:.2%} | MAE {test['mae']:.2f} | RMSE {test['rmse']:.2f}")


if __name__ == "__main__":
    main()
