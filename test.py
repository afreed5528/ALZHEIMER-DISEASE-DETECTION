import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model_path = r"alzheimers_mri_model.h5"

try:
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))  
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  
    return img_array


test_image_path = r"static\moderate demented.webp"


img_array = preprocess_image(test_image_path)


predictions = model.predict(img_array)
predicted_class = np.argmax(predictions, axis=1)

print(f"🔍 Predicted Class: {predicted_class}")
