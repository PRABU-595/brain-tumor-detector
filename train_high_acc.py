import os, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print('UPGRADING TO 70%+ ACCURACY MODEL...')

ds = r'C:\Users\iampr\Desktop\Dataset'
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    ds, target_size=(224,224), batch_size=16,
    class_mode='categorical', subset='training')
val_gen   = datagen.flow_from_directory(
    ds, target_size=(224,224), batch_size=16,
    class_mode='categorical', subset='validation')

classes = list(train_gen.class_indices.keys())
print(f'Classes: {classes}')

# --- MOBILENETV2 + FINE-TUNING ---
base = keras.applications.MobileNetV2(
    weights='imagenet', include_top=False, input_shape=(224,224,3))
base.trainable = True

# Freeze all but last 20 layers
for layer in base.layers[:-20]:
    layer.trainable = False

model = keras.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(len(classes), activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
early_stop = callbacks.EarlyStopping(
    monitor='val_accuracy', patience=5, restore_best_weights=True)
reduce_lr  = callbacks.ReduceLROnPlateau(
    monitor='val_accuracy', factor=0.5, patience=3, min_lr=1e-7)

print('FINE-TUNING FOR HIGH ACCURACY...')
history = model.fit(
    train_gen,
    epochs=30,
    validation_data=val_gen,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Save
model.save('brain_tumor_high_acc.h5')
with open('classes.txt','w') as f:
    f.write('\n'.join(classes))

print('HIGH-ACCURACY MODEL SAVED: brain_tumor_high_acc.h5')
print(f'Final Val Accuracy: {max(history.history["val_accuracy"]):.1%}')
