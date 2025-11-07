import os, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print('FIXING DATASET & TRAINING FOR 70%+ ACCURACY...')

# --- FIX CLASS NAMES ---
ds = r'C:\Users\iampr\Desktop\Dataset'
subfolders = [f for f in os.listdir(ds) if os.path.isdir(os.path.join(ds, f))]
valid_classes = [f for f in subfolders if f.lower() in ['yes', 'no']]
if 'brain_tumor_dataset' in valid_classes:
    valid_classes.remove('brain_tumor_dataset')
print(f'Using classes: {valid_classes}')

# --- HEAVY AUGMENTATION ---
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest',
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    ds, target_size=(224,224), batch_size=16,
    class_mode='categorical', subset='training',
    classes=valid_classes)
val_gen = datagen.flow_from_directory(
    ds, target_size=(224,224), batch_size=16,
    class_mode='categorical', subset='validation',
    classes=valid_classes)

print(f'Training: {train_gen.samples}, Validation: {val_gen.samples}')

# --- MOBILENETV2 FINE-TUNING ---
base = keras.applications.MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model = keras.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(len(valid_classes), activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- CALLBACKS ---
early_stop = callbacks.EarlyStopping(monitor='val_accuracy', patience=7, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.5, patience=3, min_lr=1e-7)

print('FINE-TUNING WITH EARLY STOPPING...')
history = model.fit(
    train_gen, epochs=50, validation_data=val_gen,
    callbacks=[early_stop, reduce_lr], verbose=1
)

# --- SAVE ---
model.save('brain_tumor_70acc.h5')
with open('classes.txt', 'w') as f:
    f.write('\n'.join(valid_classes))

best_acc = max(history.history['val_accuracy'])
print(f'FINAL VAL ACCURACY: {best_acc:.1%}')
print('MODEL SAVED: brain_tumor_70acc.h5')
