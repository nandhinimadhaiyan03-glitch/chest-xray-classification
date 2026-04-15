# Domain-Adaptive Synthetic Data Generation for Rare Disease Chest X-Ray Classification

## Project overview
Train a conditional DDPM model to generate synthetic chest X-rays for rare pathologies such as pleural effusion and cardiomegaly, conditioned on disease labels. Use synthetic augmentation to improve F1-score for minority classes in an imbalanced clinical dataset.

## Tech stack
- Python
- PyTorch
- Hugging Face Diffusers
- EfficientNet (classification)
- Grad-CAM
- Streamlit

## Key modules
- `classification_model.py`: EfficientNet-based classifier for chest X-ray disease labels
- `conditional_diffusion.py`: conditional diffusion model scaffolding for synthetic X-ray generation
- `train.py`: training loop for classification model
- `evaluate.py`: evaluation and F1-score reporting
- `streamlit_app.py`: simple interface for model demo and predictions

## Instructions
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Prepare your dataset as a folder tree or custom loader.
3. Train the classifier and generate the weights file:
   ```bash
   python train.py
   ```
   This creates `weights/efficientnet_classifier.pt`.
4. Evaluate the model:
   ```bash
   python evaluate.py
   ```
5. Run the demo app:
   ```bash
   python -m streamlit run streamlit_app.py
   ```

Notes:
- Create your dataset using `data/train/<class_name>` and `data/val/<class_name>` folder structure.
- If no weights file exists, the Streamlit app will create a default untrained model and warn you.

   Or on Windows, use the helper:
   ```bash
   run_streamlit.bat
   ```
