
import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
from model import StudentModel

@st.cache_resource
def load_model():
    model = StudentModel()
    model.load_state_dict(torch.load("student_model.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()

st.title("Knowledge Distillation MNIST Classifier")

file = st.file_uploader("Upload Digit Image", type=["png","jpg","jpeg"])

if file:
    image = Image.open(file).convert("L")
    st.image(image, width=150)

    transform = transforms.Compose([
        transforms.Resize((28,28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img = transform(image)
    img = img.view(-1,784)

    output = model(img)
    pred = torch.argmax(output)

    st.success(f"Prediction: {pred.item()}")
