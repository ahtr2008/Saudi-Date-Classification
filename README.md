# Saudi Date Variety Classification
**Project Author:** Turki Abdullah Almalki (تركي عبدالله المالكي)

**Course:** Computer Vision for Developers – SDAIA Academy

**Year:** 2026

## Project Overview
An image-classification project for Computer Vision for Developers (SDAIA Academy). Given one photograph of a date fruit, the system returns the predicted Saudi date variety and a softmax score. Based on the academy's course-provided `Date_Fruit_Final_Project.ipynb` exercise; this focused implementation uses one architecture, EfficientNet-B0, with portable deployment.

## Problem Description
Some date varieties look similar. The project explores whether image classification can help a consumer or merchant identify the likely variety from a photo. Input: one RGB image of one fruit. Output: one of nine known varieties and a model score. This is a classification prototype, not a food-quality, safety, authenticity, or multi-object detection system. It cannot reliably reject unknown varieties.

## Dataset & Model Used
- Dataset: [Date Fruit Image Dataset in Controlled Environment](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment) via KaggleHub. Refer to the dataset owner for its license and redistribution conditions; the source dataset itself is not bundled.
- Actual labels: Ajwa, Galaxy, Medjool, Meneifi, Nabtat Ali, Rutab, Shaishe, Sokari, Sugaey.
- 1,658 readable unique images; 0 byte-identical duplicates removed; 0 unreadable files skipped.
- Stratified 70/15/15 approximate split: 1160 training / 249 validation / 249 test images. Exact file hashes are disjoint between sets.
- Model: pretrained EfficientNet-B0, with all pretrained feature parameters frozen and only the new nine-class classifier trainable. Weighted cross-entropy uses class frequencies in training data only.

## Workflow / Architecture
1. Download labeled images and verify them; inspect class distribution.
2. Split by label before augmentation or model training.
3. Resize to 256×256; crop 224×224; convert to tensor and normalize with ImageNet mean/std. Random crop, horizontal flip, rotation ±15° and brightness jitter (0.3) only for training.
4. Train the new classifier of EfficientNet-B0 for 5 epochs, batch size 32, Adam learning rate 0.001, and class-weighted loss. Retain best epoch by validation accuracy.
5. Evaluate the retained model on untouched test data (accuracy, macro precision, macro recall and macro-F1).
6. Visualize the confusion matrix, measure CPU inference time and parameter size, show correct and incorrect test predictions, then export the model to ONNX and verify the same predicted classes.

## Results & Evaluation
Metrics are the actual outputs of the current run (range 0–1, no simulated scores).

| Model | Val macro-F1 | Test accuracy | Test macro precision | Test macro recall | Test macro-F1 | CPU ms/image | Parameters (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 0.9540 | 0.9197 | 0.9287 | 0.9212 | 0.9230 | 40.58 | 15.33 |

Model: **EfficientNet-B0**.
Validation: Macro-F1 0.9540, Accuracy 0.9518.
Held-out Test: Accuracy **0.9197** (91.97%), Macro-F1 **0.9230**.
Correct predictions: 229/249. Incorrect predictions: 20/249.
Successful prediction: Sokari/Sokari Date (124).JPG — actual: Sokari; prediction: Sokari.
Failure case: Meneifi/Meneifi Date (85).JPG — actual: Meneifi; prediction: Rutab.

Most frequent directed confusion: Galaxy -> Meneifi, 5 test image(s).

The best training epoch was 5.

![Training data distribution](results/class_distribution.png)
![Test metrics](results/model_metrics.png)
![Confusion matrix](results/confusion_matrix.png)
![Real test predictions](results/test_examples.png)

The CSV tables, split manifests, prediction records, curves and ONNX parity check are in `results/`.
The confusion pair illustrates errors, but human inspection of the samples is needed to confirm visual similarity. CPU latency excludes image loading and is not a real-phone benchmark. Performance is measured for one architecture; no claim is made that it is better than other architectures.

## Technologies Used
Python, PyTorch, torchvision, KaggleHub, scikit-learn, Pandas, NumPy, Pillow, Matplotlib, Seaborn, ONNX and ONNX Runtime; Google Colab T4 or another compatible GPU recommended. 
See `results/runtime_versions.json` for the actual versions.

## How to Run the Project
### Train and evaluate (Google Colab)
1. Open the executed project notebook (`Date_Fruit_EfficientNetB0.ipynb`).
2. Select Runtime → Change runtime type → GPU (T4 if available).
3. Run all cells top-to-bottom. If Kaggle authentication is required run `kagglehub.login()` and retry download. The user-photo upload is optional.
4. Download the executed notebook and generated output ZIP, then upload the extracted required files together with the notebook to your GitHub repository.

### Run a real image without retraining (ONNX)
Keep `predict_onnx.py`, `date_classifier.onnx`, `model_metadata.json` and `requirements.txt` in the same directory.

```bash
python -m pip install -r requirements.txt
python predict_onnx.py path/to/date_photo.jpg
```
The script prints the predicted variety, softmax score and top 3 varieties. The metadata stores the exact trained label order and preprocessing constants. `best_model.pt` also contains a portable PyTorch state dictionary and its architecture metadata (not an executable pickled model). For a real merchant workflow, a photo could be taken of an individual date and passed through this inference command; uncertain or unfamiliar varieties should be reviewed manually.
ONNX check: 8 held-out photos, matching predicted labels: True, maximum absolute logit difference: 2.0265579e-05. The CLI was also run successfully on a held-out photo, recorded in `results/deployment_demo.json`. This proves local-format inference, not deployment to a live production service.

## Future Improvements
- Collect diverse lighting/background/camera conditions and test on independently collected real-world photos.
- Inspect difficult class pairs and obtain more labeled samples where needed. If validation performance is insufficient, consider partial fine-tuning in a separate future experiment.
- Use fruit/specimen/group IDs for a grouped split if available; exact file hashes alone do not detect near-duplicates.
- Calibrate scores and define an unknown/review option instead of forcing every image into a known class.
- Measure ONNX Runtime on actual target devices, and investigate quantization with a separate accuracy check.

## SDAIA Academy GitHub Repository Link
https://github.com/SDAIAAcademy


