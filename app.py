import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

print("Enter image number: ")
n = input()


image_path = 'dataset/images/' + n + '.jpg'

image = cv2.imread(image_path)

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

text = pytesseract.image_to_string(gray)

with open(
    'output/extracted_text.txt',
    'w',
    encoding='utf-8'
) as file:

    file.write(text)

print("\nDetected Text:")
print(text)

print("\nText saved successfully!")
