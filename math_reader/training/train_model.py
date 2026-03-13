"""Train a seq2seq model to convert LaTeX math to spoken English.

Uses a small T5 model fine-tuned on the generated training data.
This handles cases where the rule-based converter fails.

Usage:
    python -m math_reader.training.train_model \\
        --data data/math_speech_train.jsonl \\
        --output models/math-to-speech \\
        --epochs 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader


class MathSpeechDataset(Dataset):
    """Dataset of (LaTeX, spoken English) pairs."""

    def __init__(self, data_path: str | Path, tokenizer, max_length: int = 128):
        self.examples = []
        with open(data_path) as f:
            for line in f:
                if line.strip():
                    self.examples.append(json.loads(line))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        source = f"latex to speech: {ex['latex']}"
        target = ex["spoken"]

        source_enc = self.tokenizer(
            source,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        target_enc = self.tokenizer(
            target,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        labels = target_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": source_enc["input_ids"].squeeze(),
            "attention_mask": source_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


def train(
    data_path: str | Path,
    output_dir: str | Path,
    model_name: str = "t5-small",
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    val_split: float = 0.1,
) -> None:
    """Train the LaTeX-to-speech model."""
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer and model: {model_name}")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    dataset = MathSpeechDataset(data_path, tokenizer)

    # Split into train/val
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"Training on {train_size} examples, validating on {val_size}")
    print(f"Device: {device}, Epochs: {epochs}, Batch size: {batch_size}")

    best_val_loss = float("inf")

    for epoch in range(epochs):
        # Training
        model.train()
        total_train_loss = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                total_val_loss += outputs.loss.item()

        avg_val_loss = total_val_loss / len(val_loader) if val_loader else 0
        print(f"Epoch {epoch + 1}/{epochs} | Train loss: {avg_train_loss:.4f} | Val loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_pretrained(output_dir / "best")
            tokenizer.save_pretrained(output_dir / "best")
            print(f"  -> Saved best model (val_loss={best_val_loss:.4f})")

    # Save final model
    model.save_pretrained(output_dir / "final")
    tokenizer.save_pretrained(output_dir / "final")
    print(f"Training complete. Models saved to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LaTeX-to-speech model")
    parser.add_argument("--data", required=True, help="Path to training data JSONL")
    parser.add_argument("--output", default="models/math-to-speech", help="Output directory")
    parser.add_argument("--model", default="t5-small", help="Base model name")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    train(
        data_path=args.data,
        output_dir=args.output,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )


if __name__ == "__main__":
    main()
