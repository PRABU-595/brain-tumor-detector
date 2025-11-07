import os, sys, numpy as np, tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def train():
    print('TRAINING TRANSFER‑LEARNING MODEL...')
    ds = r'C:\Users\iampr\Desktop\Dataset'
    if not os.path.isdir(ds):
        print(f'DATASET NOT FOUND: {ds}')
        return

    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        validation_split=0.2)

    train_gen = datagen.flow_from_directory(
        ds, target_size=(224,224), batch_size=32,
        class_mode='categorical', subset='training')
    val_gen   = datagen.flow_from_directory(
        ds, target_size=(224,224), batch_size=32,
        class_mode='categorical', subset='validation')

    classes = list(train_gen.class_indices.keys())
    print(f'Classes detected: {classes}')

    base = keras.applications.MobileNetV2(
        weights='imagenet', include_top=False, input_shape=(224,224,3))
    base.trainable = False

    model = keras.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(classes), activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    print('Training 10 epochs...')
    model.fit(train_gen, epochs=10,
              validation_data=val_gen, verbose=1)

    model.save('brain_tumor_model.h5')
    # save class names for the analyser
    with open('classes.txt','w') as f:
        f.write('\n'.join(classes))
    print('MODEL + classes.txt SAVED')
train()
