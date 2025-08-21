# === MODEL RECONSTRUCTION APENAS ===
from tensorflow.keras.layers import Input
from tensorflow.keras.applications import EfficientNetB0, VGG19, ResNet50
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

# ==== MAIN CODE ====

import os
import numpy as np
import pandas as pd
import tensorflow as tf
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import ViTForImageClassification, ViTImageProcessor
from tensorflow.keras.models import load_model
import timm
from torchvision import transforms
import seaborn as sns
import matplotlib.pyplot as plt

# === CONFIGURAÇÕES ===
csv_path = "SMDG/metadata - standardized.csv"
image_dir = "SMDG/image-full-fundus/image-full-fundus"
vit_model_path = "vit-glaucoma-output-v4"
cnn_model_paths = ["model_ResNet50.h5", "model_VGG19.h5"]
maxvit_model_path = "maxvit-glaucoma-output-final/maxvit_model.pth"
maxvit_model_name = "maxvit_base_tf_384.in1k"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
img_size_cnn = (124, 124)
img_size_vit = (224, 224)
img_size_maxvit = (384, 384)
SEED = 42

# === FILTRAR TESTE ===
df = pd.read_csv(csv_path)
df = df[(df['isColor'] == 1) & (df['types'] != -1)]
df['image'] = df['names'].apply(lambda name: os.path.join(image_dir, name + ".png"))
df = df[df['image'].apply(os.path.exists)].reset_index(drop=True)

# Primeiro split: treino (70%) e restante (30%)
train_df, temp_df = train_test_split(df, test_size=0.3, random_state=SEED)

# Segundo split: metade para val (15%) e metade para teste (15%)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=SEED)

# === DISTRIBUIÇÃO ===
def print_class_distribution(name, df):
    counts = df['types'].value_counts().sort_index()
    total = len(df)
    print(f"\n📊 Distribuição de classes em {name} (total: {total} amostras):")
    for label, count in counts.items():
        pct = count / total * 100
        print(f"  Classe {label}: {count} amostras ({pct:.2f}%)")
    print()

print_class_distribution("Treinamento", train_df)
print_class_distribution("Validação", val_df)
print_class_distribution("Teste", test_df)

image_paths = test_df['image'].tolist()
true_labels = test_df['types'].to_numpy()

# === CARREGAR MODELOS CNN ===
print("Carregando modelos CNN")
cnn_models = [load_model(path) for path in cnn_model_paths]

# === CARREGAR MODELO ViT ===
print("Carregando ViT")
vit_model = ViTForImageClassification.from_pretrained(vit_model_path)
vit_processor = ViTImageProcessor.from_pretrained(vit_model_path)
vit_model.to(device)
vit_model.eval()

# === CARREGAR MODELO MAXVIT ===
print("Carregando MaxViT")
maxvit_model = timm.create_model(maxvit_model_name, pretrained=False)
maxvit_model.reset_classifier(2)  # binária
maxvit_model.load_state_dict(torch.load(maxvit_model_path, map_location=device))
maxvit_model.to(device)
maxvit_model.eval()

# === PREPROCESSAMENTO MAXVIT ===
transform_maxvit = transforms.Compose([
    transforms.Resize((384, 384)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# === FUNÇÃO PREDIÇÃO CNNs ===
def predict_with_cnn(models, image_paths, img_size=(124, 124)):
    all_preds = []
    imgs = [
        tf.keras.preprocessing.image.img_to_array(
            tf.keras.preprocessing.image.load_img(p, target_size=img_size)
        ) / 255.0
        for p in image_paths
    ]
    imgs = np.array(imgs)

    for model in models:
        preds = model.predict(imgs, verbose=0)[:, 0]
        all_preds.append(preds)

    return all_preds

# === FUNÇÃO PREDIÇÃO ViT ===
def predict_with_vit(model, processor, image_paths, batch_size=32):
    all_preds = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = [Image.open(p).convert("RGB").resize(img_size_vit) for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            all_preds.extend(probs)
    return np.array(all_preds)

# === FUNÇÃO PREDIÇÃO MAXVIT ===
def predict_with_maxvit(model, image_paths, batch_size=32):
    all_preds = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = [transform_maxvit(Image.open(p).convert("RGB")) for p in batch_paths]
        batch_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            outputs = model(batch_tensor)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_preds.extend(probs)
    return np.array(all_preds)

# === FUNÇÃO AVALIAÇÃO INDIVIDUAL ===
def evaluate_model(y_true, y_prob, nome_modelo, save_dir="matrizes_conf"):
    y_pred = (y_prob > 0.5).astype(int)

    print(f'Y_true: {y_true}')
    print(f'Y_pred: {y_pred}')

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)

    print(f"\n📊 Resultados - {nome_modelo}:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"AUC      : {auc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title(f"Matriz de Confusão - {nome_modelo}")
    
    cm_path = os.path.join(save_dir, f"{nome_modelo}_confusion.png")
    plt.savefig(cm_path)
    plt.close()

    print(f"Matriz de confusão salva em: {cm_path}")

# === PREDIÇÕES INDIVIDUAIS ===
print("Predição CNNs")
cnn_probs = predict_with_cnn(cnn_models, image_paths)

print("Predição ViT")
vit_probs = predict_with_vit(vit_model, vit_processor, image_paths)

print("Predição MaxViT")
maxvit_probs = predict_with_maxvit(maxvit_model, image_paths)

# === AVALIAR MODELOS INDIVIDUALMENTE ===
cnn_model_names = ["ResNet50", "VGG19"]

for name, probs in zip(cnn_model_names, cnn_probs):
    evaluate_model(true_labels, probs, name)

evaluate_model(true_labels, vit_probs, "ViT")
evaluate_model(true_labels, maxvit_probs, "MaxViT")

# === VOTAÇÕES ===
all_probs = cnn_probs + [vit_probs, maxvit_probs]
all_probs = np.array(all_probs)  # shape: (num_modelos, num_exemplos)

# Média das probabilidades (soft voting)
soft_voted_probs = np.mean(all_probs, axis=0)
soft_voted_preds = (soft_voted_probs > 0.5).astype(int)

# Votação por maioria das classes (hard voting)
binary_preds = (all_probs > 0.5).astype(int)
hard_voted_preds = np.round(np.mean(binary_preds, axis=0)).astype(int)

# === AVALIAÇÃO FINAL ===
def evaluate(y_true, y_pred, y_prob, nome, save_dir="matrizes_conf"):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)

    print(f"\n📊 Resultados - {nome}:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"AUC      : {auc:.4f}")

    # Matriz de confusão
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.title(f"Matriz de Confusão - {nome}")

    os.makedirs(save_dir, exist_ok=True)
    cm_path = os.path.join(save_dir, f"{nome}_confusion.png")
    plt.savefig(cm_path)
    plt.close()

    print(f"Matriz de confusão salva em: {cm_path}")


print("avaliando soft")
evaluate(true_labels, soft_voted_preds, soft_voted_probs, nome="Soft Voting (média probabilidades)")

print("avaliando hard")
evaluate(true_labels, hard_voted_preds, soft_voted_probs, nome="Hard Voting (maioria de classes)") #Como não há probabilidades para essa votação propriamente dita, foi usada a média, mesmo que possa não ser a melhor escolha

print("fim")
