import os
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from classification_model import get_classification_model

MODEL_PATH = Path("weights/efficientnet_classifier.pt")
NUM_CLASSES = 2
CLASS_LABELS = ["healthy", "rare_pathology"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_classification_model(num_classes=NUM_CLASSES)

    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)
        st.warning(
            f"No trained weights found. A default untrained model was created at {MODEL_PATH}. "
            "Upload trained weights or run `python train.py` for meaningful predictions."
        )

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model, device


def predict(image: Image.Image, model, device):
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        label = CLASS_LABELS[int(logits.argmax(dim=1).item())]
    return label, probs


def main():
    st.title("Chest X-Ray Rare Disease Classifier")
    st.write("Upload a chest X-ray and predict pleural effusion / cardiomegaly vs normal.")

    uploaded_file = st.file_uploader("Choose a chest X-ray image", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Input image", width=512)

        try:
            model, device = load_model()
        except FileNotFoundError as exc:
            st.error(str(exc))
            return

        label, probs = predict(image, model, device)
        st.markdown(f"**Predicted label:** {label}")
        st.write({CLASS_LABELS[i]: float(probs[i]) for i in range(len(probs))})

if __name__ == "__main__":
    main()
