from flask import Flask, render_template, request, redirect, url_for, jsonify
from werkzeug.utils import secure_filename
import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

app = Flask(__name__)


model = tf.keras.models.load_model("alzheimers_mri_model.h5")


UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload')
def upload():
    return render_template('upload.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in request'})

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        print(f"✅ Image saved at: {filepath}")

        try:
           
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)

            if img_array.shape[-1] != 3:
                return jsonify({'error': 'Image must be a color image (3 channels).'})

            img_array = np.expand_dims(img_array, axis=0)
            img_array /= 255.0

           
            prediction = model.predict(img_array)
            predicted_class = np.argmax(prediction)

            classes = ['Mild Demented', 'Moderate Demented', 'Non Demented', 'Very Mild Demented']

            print(f"✅ Prediction: {classes[predicted_class]}")

            return jsonify({
                'prediction': classes[predicted_class]
            })

        except Exception as e:
            print("❌ Error during prediction:", str(e))
            return jsonify({'error': 'Error processing image. Please try again.'})

    return jsonify({'error': 'Unknown error occurred.'})

if __name__ == '__main__':
    app.run(debug=True)
