import cv2
import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model

model = load_model(
    'saved_model/prescription_model.h5'
)

data = pd.read_csv('dataset/labels.csv')

unique_labels = data['medicine'].unique()

image_path = 'dataset/images/image1.png'

image = cv2.imread(image_path)

image = cv2.resize(image, (128,128))

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

gray = gray / 255.0

gray = gray.reshape(1,128,128,1)

prediction = model.predict(gray)

predicted_class = np.argmax(prediction)

medicine_name = unique_labels[predicted_class]

print("\nPredicted Medicine:")
print(medicine_name)
