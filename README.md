# Waste Classification Using Machine Learning (ResNet18)

An image classifier that takes a photo of a piece of waste and predicts one of six categories:
**cardboard, glass, metal, paper, plastic, trash**. It uses transfer learning: a ResNet18 pretrained on
ImageNet, with its final layer replaced by a 6-class layer, built with PyTorch and run in Google Colab.

## Dataset

[Garbage Classification (Kaggle)](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification), 2,527 images:

| Class | Cardboard | Glass | Metal | Paper | Plastic | Trash | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Images | 403 | 501 | 410 | 594 | 482 | 137 | 2,527 |

The dataset is **not included** in this repo. Notes:
- The Kaggle ZIP contains two identical copies of the dataset in folders that differ only by capitalization
  (5,054 files in total). I used one copy (2,527 unique files).
- Three of the 2,527 images are byte-identical to other images under different filenames. I left them in.
- The classes are imbalanced (`trash` has 137 images vs. 594 for `paper`).

## Pipeline

1. Extract the ZIP and find the six class folders automatically.
2. Inspect class counts and sample images.
3. Resize to 224x224 and normalize with ImageNet mean/std.
4. Stratified split: 70% train / 15% validation / 15% test (fixed seed 42).
5. Load pretrained ResNet18 and replace the final layer with a 6-output layer.
6. Train in two phases: (A) only the new final layer, (B) optional fine-tuning of the whole network at a lower learning rate. The best epoch is chosen by validation accuracy.
7. Evaluate once on the held-out test set: accuracy, per-class precision/recall, confusion matrix.
8. Optional experiments (settings flags): data augmentation and class-weighted loss.
9. Demo: upload an image and get the predicted category with a confidence score.

## Repository contents

| File | Purpose |
|---|---|
| `waste_classification_resnet18.ipynb` | **Main code.** Data loading, preprocessing, training, evaluation, and demo, all in one notebook |
| `requirements.txt` | Python dependencies |
| `results/` | Saved charts (training curves, confusion matrix) |

## How to run

The notebook is designed for **Google Colab** (it uses Colab's file upload).

1. Download the dataset from the Kaggle link above and keep the ZIP.
   (Either the original `archive.zip` or a ZIP containing just one copy of the six class folders works. The notebook finds the class folders automatically.)
2. Open [Google Colab](https://colab.research.google.com), then **File → Upload notebook** and choose `waste_classification_resnet18.ipynb`.
3. **Runtime → Change runtime type → T4 GPU.**
4. Run the cells from top to bottom. When the upload cell appears, select the dataset ZIP.
5. Optional experiments: in the **Settings** cell, set `USE_AUGMENTATION` and/or `USE_CLASS_WEIGHTS` to `True` and re-run from that cell onward.

## Where the main code is

All code is in `waste_classification_resnet18.ipynb`, organized into numbered sections:

| Section | What it does |
|---|---|
| 1. Setup and settings | Imports, random seed, GPU check, experiment flags |
| 2. Upload and extract | Loads the ZIP and finds the class folders |
| 3. Inspect the data | Class counts, sample images |
| 4. Preprocessing and split | Transforms, augmentation option, stratified 70/15/15 split, DataLoaders |
| 5. Model | Pretrained ResNet18, new final layer, optional class weights |
| 6. Training | Training loop (`run_epoch`, `fit`), learning curves |
| 7. Evaluation | Test accuracy, classification report, confusion matrix, misclassified examples |
| 8. Save | Saves `waste_resnet18.pth` and the result charts |
| 9. Demo | Upload an image for a prediction and confidence (plus an optional Gradio web page) |

## Dependencies

See `requirements.txt`: PyTorch, torchvision, scikit-learn, matplotlib, NumPy, Pillow (and Gradio for the optional web demo). Google Colab already includes all of these except Gradio, which the notebook installs itself.

## Results

Baseline run (`USE_AUGMENTATION = False`, `USE_CLASS_WEIGHTS = False`, 5 epochs training only the new final layer, then 5 epochs fine-tuning the whole network). Results below are from one run with seed 42 on the 380-image test set.

| Metric | Value |
|---|---:|
| Best validation accuracy | 0.908 |
| Test accuracy | 0.916 |

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| cardboard | 0.982 | 0.900 | 0.939 | 60 |
| glass | 0.941 | 0.842 | 0.889 | 76 |
| metal | 0.870 | 0.968 | 0.916 | 62 |
| paper | 0.906 | 0.978 | 0.941 | 89 |
| plastic | 0.893 | 0.918 | 0.905 | 73 |
| trash | 0.941 | 0.800 | 0.865 | 20 |

**Observations**
- 32 of the 380 test images were misclassified.
- The most common confusions in the confusion matrix were glass predicted as plastic (7) or metal (4), and cardboard predicted as paper (5).
- `trash` recall is 0.80, but with only 20 test images each missed image moves it by 5 percentage points, so that number is noisy.
- Training accuracy reaches about 99.8% while validation accuracy is about 90.8%, so the fine-tuned model is overfitting somewhat. Augmentation is the natural next experiment.

![Training curves](results/results/training_curves.png)
![Confusion matrix](results/results/confusion_matrix.png)

Examples of misclassified test images: `results/results/misclassified_examples.png`.

The augmentation and class-weighting experiments (`USE_AUGMENTATION`, `USE_CLASS_WEIGHTS` in the Settings cell) are supported by the notebook but are **not yet run**, so no results are reported for them.

## Limitations

- Small dataset; photos are mostly a single object on a plain background, so performance on cluttered real-world photos is expected to be lower.
- `trash` is a small and visually varied class and may be harder to classify than the others.

## Acknowledgments

Dataset: Garbage Classification on Kaggle. Pretrained model: torchvision ResNet18 (ImageNet weights).
AI assistance (Claude) was used while developing the code.
