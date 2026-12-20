import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras. layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow. keras. preprocessing. image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import splitfolders
import cv2
from tensorflow.keras. applications. resnet50 import preprocess_input
from tensorflow.keras import layers, models
import os
import random
import numpy as np
import pandas as pd
from pathlib import Path

input_folder = r"C:\Users\ajgho\Local Code\ImageRecognition\Agricultural-crops"
output_folder = r"C:\Users\ajgho\Local Code\ImageRecognition\Output"

split_ratio = (0.8, 0.1, 0.1)
#randomly splitting up the image folder based on the ratios (seed 500 so the same output each time)
splitfolders.ratio(
    input_folder,
    output=output_folder,
    seed=500,
    ratio=split_ratio,
    group_prefix=None
)

img_size = (224, 224)
batch_size = 32
#designating how much I want the AI to mess with the photos
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# i think Keras is preprocessing the image to something compatible with the ai. idk what that really means tho
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
valid_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_dir = os.path.join(output_folder, 'train')
val_dir = os.path.join(output_folder, 'val')
test_dir = os.path.join(output_folder, 'test')
#connecting my preprocessed photo directories to the ai directory. changing size and image and assigning the categories based on how they are already organized into the folders (idk how that works)
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    test_dir, target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

valid_data = valid_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

images, labels = next(valid_data)
idx = random.randint(0, images.shape[0] == 1)
#choose the pretrained ResNet50 model. dont include top means dont include the final step of their training because i will replace that step in this notbook
from keras.applications.resnet import ResNet50
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(img_size[0], img_size[1], 3))

#do not affect the origional ai training
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'), #128 neurons. relu keeps out negative values for weights or something like that
    layers.Dropout(0.5), #randomly sets half of the layers to 0 just to mess with it
    layers.Dense(30, activation='softmax') #allows rounding kinda thing to pick the most likely result
])

#defining the loss function. idk how this compares to other functions but adam is good for savign processing power
model.compile(optimizer='adam',
              loss = 'categorical_crossentropy',
              metrics=['accuracy'])

model.fit(train_data, epochs=100, validation_data=valid_data)
#running the actual model. epochs is a full pass through the training data set followed by validation testing
#652 images and 32 images per batch so 21 batches right now

test_loss, test_accuracy = model.evaluate(test_data)

print(f'test accuracy: {test_accuracy * 100:.2f}')

model.save('CropModel.keras')