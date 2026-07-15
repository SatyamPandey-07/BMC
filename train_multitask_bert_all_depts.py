import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup


# ==============================================================================
# COMPREHENSIVE DEPARTMENT & PRIORITY MAPPING (ALL 13 CATEGORIES)
# ==============================================================================

dept_mapping = {
    "Pothole / Road Damage": "Road Infrastructure",
    "Street Light Failure": "Road Infrastructure",
    "Water Supply Disruption": "Water & Sanitation",
    "Water Leakage / Pipe Burst": "Water & Sanitation",
    "Drainage Overflow / Flooding": "Water & Sanitation",
    "Solid Waste / Garbage": "Sanitation",
    "Public Toilet Condition": "Sanitation",
    "Illegal Construction": "Civic Enforcement",
    "Encroachment": "Civic Enforcement",
    "Tree Fallen / Dangerous Tree": "Parks & Environment",
    "Noise / Air Pollution": "Parks & Environment",
    "Stray Animal Menace": "Public Health",
    "Health / Epidemic": "Public Health",
}

priority_map = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_department_index(dept_mapping: Dict[str, str]) -> Dict[str, int]:
    return {dept: idx for idx, dept in enumerate(sorted(set(dept_mapping.values())))}


def build_training_dataframe(
    raw_df: pd.DataFrame,
    dept_mapping: Dict[str, str],
    priority_map: Dict[str, int],
    target_samples: int = 40000,
    max_samples: int | None = None,
) -> Tuple[pd.DataFrame, Dict[str, int], Dict[str, int]]:
    valid_categories = list(dept_mapping.keys())
    df_filtered = raw_df[raw_df["complaint_category"].isin(valid_categories)].copy()

    df_filtered["department"] = df_filtered["complaint_category"].map(dept_mapping)
    df_filtered["priority"] = df_filtered["severity"].fillna("Medium").astype(str).str.capitalize()

    dept_map = build_department_index(dept_mapping)
    df_filtered["department_idx"] = df_filtered["department"].map(dept_map)
    df_filtered["priority_idx"] = df_filtered["priority"].map(priority_map)
    df_filtered = df_filtered.dropna(subset=["department_idx", "priority_idx"])

    target_total = max_samples if max_samples is not None else target_samples
    samples_per_dept = max(1, target_total // len(dept_map))

    sampled_frames: List[pd.DataFrame] = []
    for dept in sorted(dept_map.keys()):
        dept_data = df_filtered[df_filtered["department"] == dept]
        if len(dept_data) > samples_per_dept:
            sampled = dept_data.sample(n=samples_per_dept, random_state=42)
        else:
            sampled = dept_data
        sampled_frames.append(sampled)

    df_sampled = pd.concat(sampled_frames, ignore_index=True).sample(frac=1, random_state=42)
    if max_samples is not None:
        df_sampled = df_sampled.head(max_samples)

    df_sampled["title"] = "Civic Complaint reported in " + df_sampled["ward_area"].fillna("Unknown")

    def generate_description(row: pd.Series) -> str:
        photo_status = "with photo evidence" if row["has_photo_evidence"] == 1 else "without photo evidence"
        return (
            f"A {row['complaint_category'].lower()} was reported via {row['complaint_channel']} "
            f"in {row['ward_area']} ward (code: {row['ward_code']}) at a {row['property_type'].lower()} "
            f"during {row['complaint_time_of_day'].lower()} hours {photo_status}."
        )

    df_sampled["description"] = df_sampled.apply(generate_description, axis=1)
    return df_sampled, dept_map, priority_map


class MultiTaskDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int, dept_map: Dict[str, int], priority_map: Dict[str, int]):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.dept_map = dept_map
        self.priority_map = priority_map

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[index]
        text = f"Title: {row['title']} Description: {row['description']}"

        inputs = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_token_type_ids=True,
            return_tensors="pt",
        )

        return {
            "input_ids": inputs["input_ids"].flatten(),
            "attention_mask": inputs["attention_mask"].flatten(),
            "token_type_ids": inputs["token_type_ids"].flatten(),
            "dept_label": torch.tensor(int(row["department_idx"]), dtype=torch.long),
            "priority_label": torch.tensor(int(row["priority_idx"]), dtype=torch.long),
        }


class MultiTaskBERT(nn.Module):
    def __init__(self, num_departments: int, num_priorities: int = 4):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")

        print("Freezing BERT layers 0-5 (selective), leaving later layers trainable.")
        for name, param in self.bert.named_parameters():
            if "embeddings" in name:
                param.requires_grad = False
            elif "encoder.layer" in name:
                layer_num = int(name.split("encoder.layer.")[1].split(".")[0])
                if layer_num < 6:
                    param.requires_grad = False

        self.dept_adapter = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.2))
        self.priority_adapter = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.2))
        self.dept_head = nn.Linear(512, num_departments)
        self.priority_head = nn.Linear(512, num_priorities)

    def forward(self, input_ids, attention_mask, token_type_ids):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled_output = outputs.pooler_output
        dept_logits = self.dept_head(self.dept_adapter(pooled_output))
        priority_logits = self.priority_head(self.priority_adapter(pooled_output))
        return dept_logits, priority_logits


def train_model(args: argparse.Namespace) -> None:
    set_seed(42)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    data_path = Path(args.data_path).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path, usecols=[
        "complaint_category",
        "severity",
        "ward_code",
        "ward_area",
        "complaint_channel",
        "property_type",
        "complaint_time_of_day",
        "has_photo_evidence",
    ])

    df_sampled, dept_map, priority_lookup = build_training_dataframe(
        raw_df,
        dept_mapping=dept_mapping,
        priority_map=priority_map,
        target_samples=args.target_samples,
        max_samples=args.max_samples,
    )

    print(f"Rows after preparation: {len(df_sampled)}")
    print(df_sampled["department"].value_counts().to_string())

    train_split = df_sampled.sample(frac=0.8, random_state=42)
    val_split = df_sampled.drop(train_split.index)

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    train_dataset = MultiTaskDataset(train_split, tokenizer, args.max_len, dept_map, priority_map)
    val_dataset = MultiTaskDataset(val_split, tokenizer, args.max_len, dept_map, priority_map)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MultiTaskBERT(num_departments=len(dept_map), num_priorities=len(priority_map))
    model.to(device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )

    priority_counts = train_split["priority_idx"].value_counts().sort_index().values
    total_samples = len(train_split)
    class_weights = total_samples / (len(priority_map) * priority_counts)
    priority_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

    criterion_dept = nn.CrossEntropyLoss()
    criterion_priority = nn.CrossEntropyLoss(weight=priority_weights)
    alpha = 0.6
    beta = 1.4

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        print(f"\n{'=' * 60}\nEpoch {epoch + 1}/{args.epochs}\n{'=' * 60}")

        model.train()
        total_train_loss = 0.0
        progress_bar = tqdm(train_loader, desc="Training")
        for batch in progress_bar:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            dept_labels = batch["dept_label"].to(device)
            priority_labels = batch["priority_label"].to(device)

            dept_logits, priority_logits = model(input_ids, attention_mask, token_type_ids)
            loss_dept = criterion_dept(dept_logits, dept_labels)
            loss_priority = criterion_priority(priority_logits, priority_labels)
            loss = alpha * loss_dept + beta * loss_priority

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "dept_loss": f"{loss_dept.item():.4f}",
                "pri_loss": f"{loss_priority.item():.4f}",
            })

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        print(f"Average Training Loss: {avg_train_loss:.4f}")

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc="Validating")
            for batch in progress_bar:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                token_type_ids = batch["token_type_ids"].to(device)
                dept_labels = batch["dept_label"].to(device)
                priority_labels = batch["priority_label"].to(device)

                dept_logits, priority_logits = model(input_ids, attention_mask, token_type_ids)
                loss_dept = criterion_dept(dept_logits, dept_labels)
                loss_priority = criterion_priority(priority_logits, priority_labels)
                loss = alpha * loss_dept + beta * loss_priority

                total_val_loss += loss.item()
                progress_bar.set_postfix({"val_loss": f"{loss.item():.4f}"})

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        print(f"Average Validation Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), output_dir / "best_multitask_bert_all_depts.pt")
            print(f"✅ New best model saved at {output_dir / 'best_multitask_bert_all_depts.pt'}")

    torch.save(model.state_dict(), output_dir / "final_multitask_bert_all_depts.pt")

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Train Loss", marker="o")
    plt.plot(val_losses, label="Validation Loss", marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Multi-Task BERT Training Progress")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "training_curves.png")
    plt.close()

    metrics_payload = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "department_mapping": dept_mapping,
        "priority_mapping": priority_map,
    }
    (output_dir / "training_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    state_dict = torch.load(output_dir / "best_multitask_bert_all_depts.pt", map_location=device)
    dept_std = state_dict["dept_head.weight"].std().item()
    priority_std = state_dict["priority_head.weight"].std().item()

    print(f"Department Head Weight Std Dev: {dept_std:.6f}")
    print(f"Priority Head Weight Std Dev: {priority_std:.6f}")
    if dept_std > 0.05 and priority_std > 0.05:
        print("✅ SUCCESS: Weights have shifted significantly from random initialization.")
    else:
        print("⚠️ WARNING: Weights may not have learned sufficiently.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a multi-task BERT classifier for civic complaints")
    parser.add_argument("--data-path", default=str(Path(__file__).resolve().parent / "bmc_train.csv"))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--target-samples", type=int, default=40000)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="", help="Force a specific device such as cpu or cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(args)


if __name__ == "__main__":
    main()
