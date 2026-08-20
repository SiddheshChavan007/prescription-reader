import os
import cv2
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout

image_folder = 'dataset/images'
label_file = 'dataset/labels.csv'

data = pd.read_csv(label_file)

images = []
labels = []

unique_labels = data['medicine'].unique()
    
label_map = {
    label: index
    for index, label in enumerate(unique_labels)
}

for index, row in data.iterrows():

    image_path = os.path.join(
        image_folder,
        row['image_name']
    )

    image = cv2.imread(image_path)

    if image is None:
        continue

    image = cv2.resize(image, (128, 128))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = gray / 255.0

    images.append(gray)

    labels.append(
        label_map[row['medicine']]
    )

X = np.array(images)
y = np.array(labels)

X = X.reshape(-1, 128, 128, 1)

y = to_categorical(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(128,128,1)
    )
)

model.add(MaxPooling2D((2,2)))

model.add(
    Conv2D(
        64,
        (3,3),
        activation='relu'
    )
)

model.add(MaxPooling2D((2,2)))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(Dropout(0.5))

model.add(
    Dense(
        y.shape[1],
        activation='softmax'
    )
)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test, y_test)
)

model.save(
    'saved_model/prescription_model.h5'
)

print("Model trained successfully!")
