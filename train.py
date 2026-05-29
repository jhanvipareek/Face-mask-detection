import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical

with_mask_path = "dataset/with_mask"
without_mask_path = "dataset/without_mask"

data = []
labels = [] 

for img_name in os.listdir(with_mask_path):
    img_path = os.path.join(with_mask_path, img_name)
    img = cv2.imread(img_path)
    img = cv2.resize(img, (100, 100))
    data.append(img)
    labels.append(1)

for img_name in os.listdir(without_mask_path):
    img_path = os.path.join(without_mask_path, img_name)
    img = cv2.imread(img_path)
    img = cv2.resize(img, (100, 100))
    data.append(img)
    labels.append(0)

data = np.array(data) 
labels = np.array(labels)

data = data / 255.0
labels = to_categorical(labels)

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense

model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(Dense(2, activation='softmax'))


model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    x_train,
    y_train,
    epochs=10,
    validation_data=(x_test, y_test)
)

model.save("mask_detector_model.h5")