# Brain Tumor Detector

AI-powered brain tumor detection from MRI scans using **MobileNetV2** transfer learning.

## Features
- **Transfer Learning**: MobileNetV2 (ImageNet pre-trained)
- **Classes**: `No Tumor` / `Tumor`
- **Input**: 224×224 MRI images
- **Output**: Visual report with confidence score

## Files
- `train.py` → Train the model
- `predict.py` → Predict on new images
- `brain_tumor_model.h5` → Trained model (Git LFS)

## Usage
```bash
python predict.py "path/to/your_mri.jpg"