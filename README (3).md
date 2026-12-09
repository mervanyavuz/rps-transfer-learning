# Comparative Evaluation of Four Pretrained CNNs — Rock-Paper-Scissors

Lab Assignment 3 · **Mervan Yavuz (55961)**

Transfer learning with **VGG16, ResNet50, MobileNetV2 and EfficientNetB0** (Keras Applications, ImageNet weights,
`include_top=False`, new head GAP → Dropout 0.3 → Dense(3, softmax)) on the TFDS Rock-Paper-Scissors dataset.
All four models share the same split, 224×224×3 input, augmentation, optimizer settings, seed (42) and evaluation.

**Live demo:** https://YOUR-APP.streamlit.app  <!-- replace after deployment -->

## Contents

| File | Description |
|---|---|
| `RPS_Transfer_Learning.ipynb` | Full implementation: data, 4 models, feature extraction, fine-tuning, test evaluation, tables, figures |
| `results_all_metrics.csv` / `.xlsx` | All measured metrics per model |
| `comparison_table.csv`, `table1_dataset.csv`, `table2_training_config.csv` | Report tables |
| `figures/` | Fig. 1–5 (accuracy/loss curves, accuracy & F1, confusion matrices, size & inference time), demo on unseen images |
| `app.py`, `model.keras`, `model_info.json`, `requirements.txt` | Streamlit app with the deployment model |
| `demo_images/` | Unseen test images for trying the app |

## Method

- Data: official TFDS `train` split → 80 % train / 20 % validation (stratified, seed 42); official `test` split (372 images) used only for final evaluation.
- Augmentation (train only, same for all): horizontal flip, rotation ±10 %, zoom 10 %, translation 10 %.
- Model-specific `preprocess_input` for each architecture.
- Stage 1 feature extraction: frozen backbone, Adam 1e-4, up to 15 epochs. Stage 2 fine-tuning: last backbone stage unfrozen (BatchNorm frozen), Adam 1e-5, up to 8 epochs. Early stopping on validation loss; best checkpoint selected on validation data.
- Metrics: accuracy, macro precision/recall/F1, macro one-vs-rest ROC-AUC, confusion matrix, training time, inference time (batch 1, warm-up + 100 runs), model size, parameter counts.

## Results

See `results_all_metrics.csv` and the notebook (Tables 3–4).

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## References

- TensorFlow Datasets — rock_paper_scissors (Laurence Moroney, CC BY 2.0): https://www.tensorflow.org/datasets/catalog/rock_paper_scissors
- Keras Applications: https://keras.io/api/applications/
- TensorFlow: https://www.tensorflow.org/
