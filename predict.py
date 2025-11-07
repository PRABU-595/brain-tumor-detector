# predict.py - Brain Tumor Detector (VS CODE READY)
import os
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import json
import datetime
import warnings

# === SUPPRESS LOGS ===
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# === FIND MODEL AUTOMATICALLY ===
current_dir = os.path.dirname(__file__)  # Folder of this script
model_path = None
for file in os.listdir(current_dir):
    if file.startswith('brain_tumor') and file.endswith('.h5'):
        model_path = os.path.join(current_dir, file)
        break

if not model_path or not os.path.isfile(model_path):
    print("MODEL NOT FOUND!")
    print("   → Make sure your model file (e.g., brain_tumor_model.h5) is in:")
    print(f"   → {current_dir}")
    exit()

print(f"Model loaded: {os.path.basename(model_path)}")

# === AUTO DETECT CLASSES FROM DATASET ===
dataset_path = r'C:\Users\iampr\Desktop\Dataset\brain_tumor_dataset'
if not os.path.exists(dataset_path):
    print(f"DATASET NOT FOUND: {dataset_path}")
    exit()

classes = sorted([
    d for d in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, d)) and d.lower() in ['yes', 'no']
])
if len(classes) != 2:
    print(f"Expected 'yes' and 'no' folders. Found: {classes}")
    exit()

class_map = {'no': 'No Tumor', 'yes': 'Tumor'}
display_classes = [class_map[c] for c in classes]
print(f"Classes: {display_classes}")

# === CHANGE YOUR IMAGE PATH HERE ===
img_path = r"C:\Users\iampr\Desktop\Dataset\yes\Y103.jpg"  # ← CHANGE THIS

if not os.path.isfile(img_path):
    print(f"IMAGE NOT FOUND: {img_path}")
    exit()

# === LOAD MODEL & PREDICT ===
model = tf.keras.models.load_model(model_path, compile=False)
img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
x = np.expand_dims(tf.keras.preprocessing.image.img_to_array(img), 0) / 255.0
pred_prob = model.predict(x, verbose=0)[0]

pred_idx = np.argmax(pred_prob)
pred_label_raw = classes[pred_idx]
pred_label = class_map[pred_label_raw]
pred_conf = float(pred_prob[pred_idx])

# === CREATE OUTPUT FOLDER ===
folder = f'Prediction_{datetime.datetime.now():%Y%m%d_%H%M%S}'
os.makedirs(folder, exist_ok=True)

# === VISUALIZATION ===
orig = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Image + Result
ax1.imshow(orig)
ax1.axis('off')
color = 'red' if pred_label == 'Tumor' else 'green'
ax1.set_title(f'{pred_label}\n{round(pred_conf*100, 1)}%', 
              fontsize=18, color=color, fontweight='bold')

# Confidence Bar
ax2.bar(display_classes, pred_prob, color=['lightgreen', 'lightcoral'], edgecolor='black')
ax2.set_ylim(0, 1)
ax2.set_title('Confidence')
for i, p in enumerate(pred_prob):
    ax2.text(i, p + 0.03, f'{round(p*100, 1)}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{folder}/result.png', dpi=400, bbox_inches='tight')
plt.close()

# === SAVE LOG & METRICS ===
log = f'PREDICTION: {pred_label}\nCONFIDENCE: {round(pred_conf*100, 1)}%\nIMAGE: {os.path.basename(img_path)}\nFOLDER: {folder}'
with open(f'{folder}/result.txt', 'w') as f:
    f.write(log)

metrics = {
    'prediction': pred_label,
    'confidence': round(pred_conf*100, 1),
    'image': os.path.basename(img_path),
    'folder': folder,
    'classes': display_classes
}
with open(f'{folder}/metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

# === FINAL RESULT ===
print(f"\n{pred_label} ({round(pred_conf*100, 1)}%)")
print(f"Report saved → {folder}/result.png")