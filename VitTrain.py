import os
import numpy as np
import pandas as pd
import torch
import random
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    ViTImageProcessor, Trainer, TrainingArguments, default_data_collator, EarlyStoppingCallback
)
from evaluate import load as load_metric
from datasets import Dataset, DatasetDict, Features, ClassLabel, Image as HFImage
from torch.utils.data import Dataset as TorchDataset
import torch.nn as nn
from transformers import ViTModel

# === SEED ===
SEED = 42
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
set_seed(42)

# === CONFIG ===
csv_path = "SMDG/metadata - standardized.csv"
image_dir = "SMDG/image-full-fundus/image-full-fundus"
model_name_or_path = "google/vit-base-patch16-224-in21k"
output_dir = "./vit-glaucoma-output-v4"


# === CSV E FILTRO ===
df = pd.read_csv(csv_path)
df = df[(df['isColor'] == 1) & (df['types'] != -1)]
df['image'] = df['names'].apply(lambda name: os.path.join(image_dir, name + ".png"))
df['labels'] = df['types']
df = df[df['image'].apply(os.path.exists)].reset_index(drop=True)

# === SPLIT ===
# Primeiro split: treino (70%) e restante (30%)
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=SEED)

# Segundo split: metade para val (15%) e metade para teste (15%)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED)


# === PRINTAR DISTRIBUIÇÃO ===
def print_class_distribution(name, df):
    counts = df['labels'].value_counts().sort_index()
    total = len(df)
    print(f"\n📊 Distribuição de classes em {name} (total: {total} amostras):")
    for label, count in counts.items():
        pct = count / total * 100
        print(f"  Classe {label}: {count} amostras ({pct:.2f}%)")
    print()

print_class_distribution("Treinamento", train_df)
print_class_distribution("Validação", val_df)
print_class_distribution("Teste", test_df)

# === LABELS ===
label_list = sorted(df['labels'].unique())
label2id = {str(label): i for i, label in enumerate(label_list)}
id2label = {i: str(label) for i, label in enumerate(label_list)}

features = Features({
    'image': HFImage(),
    'labels': ClassLabel(names=[str(label) for label in label_list])
})

datasets_dict = DatasetDict({
    'train': Dataset.from_pandas(train_df[['image', 'labels']], preserve_index=False).cast(features),
    'validation': Dataset.from_pandas(val_df[['image', 'labels']], preserve_index=False).cast(features),
    'test': Dataset.from_pandas(test_df[['image', 'labels']], preserve_index=False).cast(features),
})

feature_extractor = ViTImageProcessor.from_pretrained(model_name_or_path)

class GlaucomaDatasetUnified(TorchDataset):
    def __init__(self, hf_dataset, feature_extractor):
        self.dataset = hf_dataset
        self.feature_extractor = feature_extractor

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image_path = item['image']
        if isinstance(image_path, dict) and 'path' in image_path:
            image_path = image_path['path']
        if isinstance(image_path, PILImage.Image):
            image = image_path.convert("RGB").resize((224, 224), PILImage.BILINEAR)
        else:
            image = PILImage.open(image_path).convert("RGB").resize((224, 224), PILImage.BILINEAR)

        inputs = self.feature_extractor(images=image, return_tensors="pt")
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        inputs['labels'] = torch.tensor(item['labels'], dtype=torch.long)
        return inputs

train_dataset = GlaucomaDatasetUnified(datasets_dict['train'], feature_extractor)
val_dataset = GlaucomaDatasetUnified(datasets_dict['validation'], feature_extractor)
test_dataset = GlaucomaDatasetUnified(datasets_dict['test'], feature_extractor)

# === MÉTRICAS ===
accuracy_metric = load_metric("accuracy")
precision_metric = load_metric("precision")
recall_metric = load_metric("recall")
roc_auc_metric = load_metric("roc_auc")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    preds = np.argmax(probs, axis=-1)

    if probs.shape[1] == 2:
        auc = roc_auc_metric.compute(
            prediction_scores=probs[:, 1], 
            references=labels,
            average="weighted"
        )["roc_auc"]
    else:
        auc = float("nan")

    accuracy = accuracy_metric.compute(predictions=preds, references=labels)
    precision = precision_metric.compute(predictions=preds, references=labels, average='weighted')
    recall = recall_metric.compute(predictions=preds, references=labels, average='weighted')
    f1 = f1_score(labels, preds, average='weighted')

    print(f"\nEval Results:\n"
          f"Acc: {accuracy['accuracy']:.4f} | "
          f"Prec: {precision['precision']:.4f} | "
          f"Recall: {recall['recall']:.4f} | "
          f"F1: {f1:.4f} | "
          f"AUC: {auc:.4f}\n")

    return {
        "accuracy": accuracy["accuracy"],
        "precision": precision["precision"],
        "recall": recall["recall"],
        "f1": f1,
        "roc_auc": auc
    }


# === MODELO ===
from transformers import ViTForImageClassification

model = ViTForImageClassification.from_pretrained(
    model_name_or_path,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)

train_size = len(train_dataset)
batch_size = 32
num_epochs = 25
total_steps = (train_size // batch_size) * num_epochs
warmup_steps = int(total_steps * 0.1)

# === TRAINING ARGUMENTS COM COSINE COM RESTART ===
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=batch_size,
    num_train_epochs=num_epochs,
    learning_rate=1e-5,
    lr_scheduler_type="cosine_with_restarts",
    warmup_steps=warmup_steps,
    fp16=True,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="recall",
    save_strategy="steps",
    save_steps=500,
    logging_strategy="steps",
    logging_steps=100,
    eval_strategy="steps",
    eval_steps=500
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=default_data_collator,
    compute_metrics=compute_metrics,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=feature_extractor,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=7)]
)

# === TREINAMENTO ===
train_results = trainer.train()
trainer.save_model()
trainer.save_metrics("train", train_results.metrics)

print("\n== AVALIAÇÃO FINAL NO CONJUNTO DE TREINAMENTO ==")
train_metrics = trainer.evaluate(train_dataset)
trainer.save_metrics("train_eval", train_metrics)

print("\n== AVALIAÇÃO FINAL NO CONJUNTO DE TESTE ==")
metrics = trainer.evaluate(test_dataset)
trainer.save_metrics("eval", metrics)

# === MATRIZ DE CONFUSÃO ===
print("Gerando matriz de confusão...")
predictions = trainer.predict(test_dataset)
predicted_classes = np.argmax(predictions.predictions, axis=-1)
true_classes = [test_dataset[i]['labels'].item() for i in range(len(test_dataset))]

conf_matrix = confusion_matrix(true_classes, predicted_classes)

plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_list, yticklabels=label_list)
plt.xlabel('Predição')
plt.ylabel('Real')
plt.title('Matriz de Confusão ViT Glaucoma')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix_vit_cosine_restart.png"))
plt.close()

print("✅ Finalizado com sucesso!")