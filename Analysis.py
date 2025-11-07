# predict.py - Brain Tumor Detector (VS Code Ready)
import os
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import datetime
import warnings

# Suppress warnings and logs
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
tf.get_logger().setLevel('ERROR')

# === CONFIG ===
model_path = 'brain_tumor_model.h5'
classes = ['No Tumor', 'Tumor']  # 0: No Tumor, 1: Tumor

# CHANGE THIS TO YOUR IMAGE PATH
img_path = r'C:\Users\iampr\Desktop\Dataset\brain_tumor_dataset\yes\Y2.jpg'

# === VALIDATION ===
if not os.path.isfile(model_path):
    print("MODEL NOT FOUND: brain_tumor_model.h5")
    exit()

if not os.path.isfile(img_path):
    print(f"IMAGE NOT FOUND: {img_path}")
    exit()

# === LOAD MODEL ===
model = tf.keras.models.load_model(model_path, compile=False)

# === PREDICTION ===
img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
x = np.expand_dims(tf.keras.preprocessing.image.img_to_array(img), 0) / 255.0
pred = model.predict(x, verbose=0)[0]

pred_idx = np.argmax(pred)
pred_label = classes[pred_idx]
pred_conf = float(pred[pred_idx])

# === CREATE OUTPUT FOLDER ===
folder = f'Prediction_{datetime.datetime.now():%Y%m%d_%H%M%S}'
os.makedirs(folder, exist_ok=True)

# === VISUALIZATION ===
orig = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Original Image + Prediction
ax1.imshow(orig)
ax1.axis('off')
color = 'red' if pred_label == 'Tumor' else 'green'
ax1.set_title(f'{pred_label}\n{round(pred_conf*100, 1)}%', 
              fontsize=18, color=color, fontweight='bold')

# Confidence Bar
ax2.bar(classes, pred, color=['lightgreen', 'lightcoral'], edgecolor='black')
ax2.set_ylim(0, 1)
ax2.set_title('Confidence')
for i, p in enumerate(pred):
    ax2.text(i, p + 0.03, f'{round(p*100, 1)}%', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(f'{folder}/result.png', dpi=400, bbox_inches='tight')
plt.close()

# === FINAL OUTPUT ===
print(f'{pred_label} ({round(pred_conf*100, 1)}%) → {folder}')