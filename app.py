from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import io
import base64
import joblib
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = 'digit_model.pkl'
model = None

def load_model():
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            print("Model loaded successfully.")
        else:
            print(f"Model file {MODEL_PATH} not found.")
            model = None
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

load_model()

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        load_model()
        if model is None:
            return jsonify({'error': 'Model not loaded. Train the model first.'}), 500

    try:
        data = request.get_json()
        image_data = data['image']
        
        # Decode base64 image
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        # --- Robust Preprocessing ---
        # 1. Convert to grayscale
        image = image.convert('L')
        img_array = np.array(image)
        
        # 2. Invert (Background: Black=0, Digit: White=255)
        # User draws Black on White, so we need to invert
        img_array = 255 - img_array
        
        # 3. Find Bounding Box
        rows = np.any(img_array > 50, axis=1)
        cols = np.any(img_array > 50, axis=0)
        
        if not np.any(rows):
            # Empty image
            return jsonify({'digit': -1, 'confidence': 0.0, 'debug_img': ''})
            
        ymin, ymax = np.where(rows)[0][[0, -1]]
        xmin, xmax = np.where(cols)[0][[0, -1]]
        
        # Crop to bounding box
        cropped = img_array[ymin:ymax+1, xmin:xmax+1]
        
        # 4. Resize to fit in 20x20 box (preserve aspect ratio)
        h, w = cropped.shape
        scale = 20.0 / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        cropped_pil = Image.fromarray(cropped.astype(np.uint8))
        resized_pil = cropped_pil.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
        resized = np.array(resized_pil)
        
        # 5. Paste into 28x28 using Center of Mass (CoM)
        from scipy.ndimage import center_of_mass
        
        # Create a temporary 28x28 geometric-centered image first
        temp_image = np.zeros((28, 28), dtype=np.uint8)
        y_geo = (28 - new_h) // 2
        x_geo = (28 - new_w) // 2
        temp_image[y_geo:y_geo+new_h, x_geo:x_geo+new_w] = resized
        
        # Calculate Center of Mass
        cy, cx = center_of_mass(temp_image)
        
        # Shift to center the CoM at (14, 14)
        shift_y = 14 - cy
        shift_x = 14 - cx
        
        # Apply shift using affine transform (or simple roll/interpolation)
        from scipy.ndimage import shift
        final_image = shift(temp_image, shift=[shift_y, shift_x], mode='constant', cval=0)
        
        # Debug: Encode processed image to send back
        debug_pil = Image.fromarray(final_image.astype(np.uint8))
        buffered = io.BytesIO()
        debug_pil.save(buffered, format="PNG")
        debug_img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        # 6. Normalize and Reshape for Model
        from scipy.ndimage import gaussian_filter
        # Apply slight blur to match MNIST soft edges
        final_image = gaussian_filter(final_image, sigma=0.5)
        
        input_data = final_image.astype(np.float32) / 255.0
        input_data = input_data.reshape(1, 784)
        
        # Predict
        prediction = model.predict(input_data)
        predicted_digit = int(prediction[0])
        
        # Confidence
        try:
            probas = model.predict_proba(input_data)
            confidence = float(np.max(probas[0]))
        except:
            confidence = 1.0
        
        return jsonify({
            'digit': predicted_digit,
            'confidence': confidence,
            'debug_img': debug_img_str
        })
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
