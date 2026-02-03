import streamlit as st
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# =========================
# ✅ CONFIGURATION
# =========================
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 5
DATASET_PATHS = ["dt1"]  # your dataset folder

# =========================
# ✅ TRANSFORMS
# =========================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
])

# =========================
# ✅ LOAD DATASETS
# =========================
def load_datasets(paths):
    all_datasets = []
    for p in paths:
        if not os.path.isdir(p):
            st.error(f"Dataset path not found: {p}")
            continue

        ds = datasets.ImageFolder(p, transform=transform)
        all_datasets.append(ds)
    return all_datasets

# =========================
# ✅ CLASS DISTRIBUTION
# =========================
def get_class_distribution(dataset):
    counter = {}
    for _, label in dataset:
        counter[label] = counter.get(label, 0) + 1
    return counter

# =========================
# ✅ SAMPLE IMAGE VIEWER
# =========================
def show_sample_images(dataset, title):
    fig, ax = plt.subplots(2, 4, figsize=(10, 6))
    for i in range(8):
        img, label = dataset[i]
        ax[i//4][i%4].imshow(img.permute(1, 2, 0))
        ax[i//4][i%4].set_title(dataset.classes[label])
        ax[i//4][i%4].axis("off")
    st.pyplot(fig)

# =========================
# ✅ MODEL SETUP (ShuffleNet / MobileNet)
# =========================
def build_model(num_classes):
    model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# =========================
# ✅ TRAIN FUNCTION
# =========================
def train_model(model, dataloader, criterion, optimizer):
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0
        for img, label in tqdm(dataloader):
            img, label = img.to(device), label.to(device)

            optimizer.zero_grad()
            out = model(img)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        st.write(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss:.4f}")

# =========================
# ✅ PREDICT SINGLE IMAGE
# =========================
def predict_image(model, img):
    img = transform(img).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        output = model(img)
        _, pred = torch.max(output, 1)
    return pred.item()

# =========================
# ✅ STREAMLIT UI
# =========================
st.title("📌 Image Classification – Streamlit App")
st.write("Built automatically from your notebook ✅")

# Load dataset
datasets_loaded = load_datasets(DATASET_PATHS)

if len(datasets_loaded) == 0:
    st.stop()

dataset = datasets_loaded[0]
class_names = dataset.classes

st.subheader("✅ Class Distribution")
dist = get_class_distribution(dataset)
st.write(dist)

# Show sample images
st.subheader("✅ Sample Images")
show_sample_images(dataset, "Samples")

# Dataloader
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Setup model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(num_classes=len(class_names)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Train model button
if st.button("🚀 Train Model"):
    train_model(model, dataloader, criterion, optimizer)
    st.success("Training Complete ✅")

# Image Upload Prediction
st.subheader("🔍 Try a Prediction")
uploaded = st.file_uploader("Upload Image", type=['jpg', 'png', 'jpeg'])

if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Image", width=250)

    pred = predict_image(model, img)
    st.success(f"✅ Prediction: **{class_names[pred]}**")
