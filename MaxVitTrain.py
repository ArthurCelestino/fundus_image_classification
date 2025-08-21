import os
import numpy as np
import pandas as pd
import torch
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict, Features, ClassLabel, Image as HFImage
from torch.utils.data import Dataset as TorchDataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import timm
import torch.nn.functional as F
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
import random
from sklearn.metrics import roc_auc_score

SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# === CONFIG ===
csv_path = "SMDG/metadata - standardized.csv"
image_dir = "SMDG/image-full-fundus/image-full-fundus"
model_name = "maxvit_base_tf_384.in1k"
output_dir = "./maxvit-glaucoma-output-final"
os.makedirs(output_dir, exist_ok=True)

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


# === DISTRIBUIÇÃO ===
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

# === TRANSFORMS PARA MAXVIT ===
transform = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

class GlaucomaDatasetUnified(TorchDataset):
    def __init__(self, hf_dataset, transform):
        self.dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image_data = item['image']
        if isinstance(image_data, PILImage.Image):
            image = image_data.convert("RGB")
        elif isinstance(image_data, dict) and 'path' in image_data:
            image = PILImage.open(image_data['path']).convert("RGB")
        else:
            image = PILImage.open(image_data).convert("RGB")
        image = self.transform(image)
        label = torch.tensor(item['labels'], dtype=torch.long)
        return {"pixel_values": image, "labels": label}

train_dataset = GlaucomaDatasetUnified(datasets_dict['train'], transform)
val_dataset = GlaucomaDatasetUnified(datasets_dict['validation'], transform)
test_dataset = GlaucomaDatasetUnified(datasets_dict['test'], transform)

# === MODELO MAXVIT ===
model = timm.create_model(model_name, pretrained=True)
model.reset_classifier(len(label_list))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# === TRAINING COM VALIDACAO E METRICAS ===
batch_size = 4
epochs = 10
optimizer = AdamW(model.parameters(), lr=1e-4)
scaler = GradScaler()
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            inputs = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)

            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted')
    rec = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')

    try:
        auc = roc_auc_score(all_labels, [p[1] for p in all_probs])
    except ValueError:
        auc = float('nan')  # Caso AUC não possa ser calculado

    return acc, prec, rec, f1, auc

for epoch in range(epochs):
    print(f"\n🔁 Epoch {epoch+1}/{epochs}")
    model.train()
    train_loss = 0.0
    for batch in tqdm(train_loader):
        inputs = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        with autocast():
            outputs = model(inputs)
            loss = F.cross_entropy(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.empty_cache()

        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    train_acc, train_prec, train_rec, train_f1, train_auc = evaluate(model, train_loader)
    val_acc, val_prec, val_rec, val_f1, val_auc = evaluate(model, val_loader)

    print(f"📉 Treino -> Loss: {avg_train_loss:.4f} | Acc: {train_acc:.4f} | Prec: {train_prec:.4f} | Recall: {train_rec:.4f} | F1: {train_f1:.4f} | AUC: {train_auc:.4f}")
    print(f"📊 Validação -> Acc: {val_acc:.4f} | Prec: {val_prec:.4f} | Recall: {val_rec:.4f} | F1: {val_f1:.4f} | AUC: {val_auc:.4f}")

# === SALVAR MODELO ===
torch.save(model.state_dict(), os.path.join(output_dir, "maxvit_model.pth"))

# === AVALIAÇÃO FINAL ===
test_loader = DataLoader(test_dataset, batch_size=4)
test_acc, test_prec, test_rec, test_f1, test_auc = evaluate(model, test_loader)
print(f"\n✅ Teste Final:\nAccuracy: {test_acc:.4f} | Precision: {test_prec:.4f} | Recall: {test_rec:.4f} | F1: {test_f1:.4f} | AUC: {test_auc:.4f}")

# === MATRIZ DE CONFUSÃO ===
model.eval()
all_preds = []
all_labels = []
with torch.no_grad():
    for batch in test_loader:
        inputs = batch['pixel_values'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(inputs)
        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

conf_matrix = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 7))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_list, yticklabels=label_list)
plt.xlabel('Predição')
plt.ylabel('Real')
plt.title('Matriz de Confusão MaxViT Glaucoma')
plt.savefig(os.path.join(output_dir, "confusion_matrix_maxvit.png"))
plt.close()

print("\n Finalizado com sucesso!")