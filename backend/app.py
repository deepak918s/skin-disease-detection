# app.py - Flask Backend with CNN Model
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)
CORS(app)

# CNN Model Architecture
def create_cnn_model(input_shape=(224, 224, 3), num_classes=5):
    """
    Creates a CNN model for skin disease classification
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

# Class labels
CLASS_LABELS = {
    0: 'Acne Vulgaris',
    1: 'Melanoma (Skin Cancer)',
    2: 'Atopic Dermatitis (Eczema)',
    3: 'Psoriasis',
    4: 'Healthy Skin'
}

# Disease Information
DISEASE_INFO = {
    'Acne Vulgaris': {
        'description': 'A common skin condition causing pimples and oily skin',
        'symptoms': ['Blackheads', 'Whiteheads', 'Pimples', 'Oily skin'],
        'recommendation': 'Consult a dermatologist for proper treatment. Keep skin clean and avoid touching face.',
        'severity': 'Moderate'
    },
    'Melanoma (Skin Cancer)': {
        'description': 'A serious form of skin cancer that develops in melanocytes',
        'symptoms': ['Irregular mole shape', 'Multiple colors', 'Changing size', 'Asymmetry'],
        'recommendation': 'URGENT: Consult an oncologist or dermatologist immediately for biopsy.',
        'severity': 'Critical'
    },
    'Atopic Dermatitis (Eczema)': {
        'description': 'An inflammatory skin condition causing itchy, red patches',
        'symptoms': ['Dry skin', 'Itching', 'Red patches', 'Skin rashes'],
        'recommendation': 'Use moisturizers and avoid triggers. Consult dermatologist for prescription treatments.',
        'severity': 'Moderate'
    },
    'Psoriasis': {
        'description': 'An autoimmune condition causing rapid skin cell buildup',
        'symptoms': ['Thick red patches', 'Silvery scales', 'Dry cracked skin', 'Itching'],
        'recommendation': 'Requires ongoing treatment. Consult dermatologist for medication options.',
        'severity': 'Moderate'
    },
    'Healthy Skin': {
        'description': 'No significant skin conditions detected',
        'symptoms': ['Clear complexion', 'Even tone', 'No inflammation'],
        'recommendation': 'Maintain good skincare routine and sun protection.',
        'severity': 'None'
    }
}

# Load or create model
MODEL_PATH = 'skin_disease_model.h5'

try:
    model = keras.models.load_model(MODEL_PATH)
    print("Loaded existing model")
except:
    print("Creating new model")
    model = create_cnn_model()
    # In production, you would train the model here
    # For demo purposes, we'll create it without training

def preprocess_image(image_bytes):
    """
    Preprocesses the uploaded image for model prediction
    """
    # Load image
    img = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB if necessary
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize to model input size
    img = img.resize((224, 224))
    
    # Convert to numpy array and normalize
    img_array = np.array(img) / 255.0
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

@app.route('/predict', methods=['POST'])
def predict():
    """
    Endpoint for skin disease prediction
    """
    try:
        # Check if image is in request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        # Get image file
        image_file = request.files['image']
        
        # Read image bytes
        image_bytes = image_file.read()
        
        # Preprocess image
        processed_image = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(processed_image)
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        # Get disease information
        disease_name = CLASS_LABELS[predicted_class]
        disease_details = DISEASE_INFO[disease_name]
        
        # Prepare response
        response = {
            'name': disease_name,
            'confidence': confidence,
            'description': disease_details['description'],
            'symptoms': disease_details['symptoms'],
            'recommendation': disease_details['recommendation'],
            'severity': disease_details['severity'],
            'all_predictions': {
                CLASS_LABELS[i]: float(predictions[0][i]) 
                for i in range(len(CLASS_LABELS))
            }
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint
    """
    return jsonify({'status': 'healthy', 'model_loaded': model is not None}), 200

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)