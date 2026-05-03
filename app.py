from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import os
import cv2
import torch
import torch.nn as nn
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import json
import threading
import time
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import sqlite3

# Import IoT module
from iot import IoTController

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this-in-production'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==========================================
# GLOBAL VARIABLES
# ==========================================
iot_controller = None
sensor_data = {
    'soil_moisture': 0,
    'temperature': 0,
    'humidity': 0,
    'connected': False,
    'last_update': None
}

# database file (SQLite)
DATABASE = os.path.join(os.path.dirname(__file__), 'users.db')

# ==========================================
# DATABASE UTILITIES
# ==========================================

def init_db():
    """Create user table if it doesn't already exist."""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute(
        '''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname TEXT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
        '''
    )
    conn.commit()
    conn.close()

# make sure DB ready even when running under WSGI or import
@app.before_first_request
def ensure_db():
    init_db()


def get_user(username):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute('SELECT id, fullname, username, password FROM users WHERE username = ?', (username,))
    row = cursor.fetchone()
    conn.close()
    return row  # tuple or None


def create_user(fullname, username, password):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO users (fullname, username, password) VALUES (?, ?, ?)',
        (fullname, username, password)
    )
    conn.commit()
    conn.close()

# ==========================================
# MODEL CONFIGURATION
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 40
MODEL_PATH = "pest_model.pth"
JSON_PATH = "pest_details.json"

# Load pest details from JSON
if os.path.exists(JSON_PATH):
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        PEST_INFO = json.load(f)
    print(f" Loaded pest details from {JSON_PATH}")
else:
    PEST_INFO = {}
    print("pest_details.json not found. Using default data.")


# ==========================================
# MODEL DEFINITION
# ==========================================
class InsectModel(nn.Module):
    def __init__(self, num_classes):
        super(InsectModel, self).__init__()
        self.model = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)


# Load model
model = None
try:
    model = InsectModel(NUM_CLASSES)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        print(f" Model loaded from {MODEL_PATH}")
    else:
        print("⚠ Model file not found. Prediction will use demo mode.")
        model = None
except Exception as e:
    print(f" Error loading model: {e}")
    model = None

# Image transform
transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def allowed_file(filename):
    """Check if file extension is allowed"""
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_pest(image_path):
    """Predict pest from image"""
    if model is None:
        # Demo mode - simulate prediction
        demo_pests = ["1", "5", "10", "15", "20"]
        pest_id = np.random.choice(demo_pests)
        confidence = np.random.uniform(0.75, 0.95)

        details = PEST_INFO.get(pest_id, {
            "name": f"Sample Pest {pest_id}",
            "description": "This is a demo prediction. Please load the actual model.",
            "prevention": "Demo prevention methods.",
            "pesticides": "Demo pesticide recommendations."
        })
        return details, confidence

    try:
        # Read and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        transformed = transform(image=image_rgb)
        image_tensor = transformed['image'].unsqueeze(0).to(DEVICE)

        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            top_prob, top_idx = torch.max(probs, dim=1)

        pest_id = str(top_idx.item() + 1)
        confidence = float(top_prob.item())

        # Get pest details
        details = PEST_INFO.get(pest_id, {
            "name": f"Unknown Pest ({pest_id})",
            "description": "No information available.",
            "prevention": "No prevention data available.",
            "pesticides": "No pesticide data available."
        })

        return details, confidence

    except Exception as e:
        print(f"Error in prediction: {e}")
        raise


def start_spraying_async(duration_ms=5000):
    def spray_task():
        global iot_controller
        if iot_controller and iot_controller.is_connected():
            # Send signal to start pump (value: 2)
            iot_controller.send_command(2)
            print(" Spraying started...")

            # Wait for specified duration
            time.sleep(duration_ms / 1000.0)

            # Send signal to stop pump (value: 1)
            iot_controller.send_command(1)
            print(" Spraying stopped")

            time.sleep(0.5)
            
            # Send completion signal (value: 3)
            iot_controller.send_command(3)
            print(" Automatic spraying cycle completed - Signal 3 sent")
        else:
            print(" IoT not connected. Spraying simulation only.")
            time.sleep(duration_ms / 1000.0)

    thread = threading.Thread(target=spray_task)
    thread.daemon = True
    thread.start()


# ==========================================
# ROUTES
# ==========================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if not username or not password:
            error = "Please enter both username and password."
        else:
            user = get_user(username)
            if user and check_password_hash(user[3], password):
                session['logged_in'] = True
                session['username'] = username
                return redirect(url_for('dashboard'))
            else:
                error = "Invalid credentials"

    return render_template('login.html', error=error)


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Registration page"""
    error = None
    if request.method == 'POST':
        fullname = request.form.get('fullname', '').strip()
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')
        print(f"Register attempt: fullname={fullname} username={username}")

        # basic server-side validation
        if not fullname or not username or not password or not confirm:
            error = "All fields are required."
        elif len(username) < 4:
            error = "Username must be at least 4 characters."
        elif len(password) < 3:
            error = "Password must be at least 6 characters."
        elif password != confirm:
            error = "Passwords do not match."
        elif get_user(username):
            error = "Username already taken."
        else:
            # create user with hashed password
            hashed = generate_password_hash(password)
            try:
                create_user(fullname, username, hashed)
                print(f"New user created: {username}")
                return redirect(url_for('login'))
            except Exception as e:
                error = f"Registration error: {e}"
                print(error)

    return render_template('register.html', error=error)


@app.route('/logout')
def logout():
    """Logout"""
    session.clear()
    return redirect(url_for('index'))


@app.route('/dashboard')
def dashboard():
    """Main dashboard - requires login"""
    if not session.get('logged_in'):
        return redirect(url_for('login'))

    return render_template('dashboard.html')


@app.route('/api/sensor_data')
def get_sensor_data():
    """API endpoint to get current sensor readings"""
    return jsonify(sensor_data)


@app.route('/api/upload_image', methods=['POST'])
def upload_image():
    """API endpoint to upload and predict pest"""
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if file and allowed_file(file.filename):
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # Predict pest
            details, confidence = predict_pest(filepath)

            # Determine if pest detected (threshold: 50%)
            pest_detected = confidence > 0.5

            result = {
                'success': True,
                'pest_detected': pest_detected,
                'pest_name': details.get('name', 'Unknown'),
                'confidence': round(confidence * 100, 2),
                'description': details.get('description', ''),
                'prevention': details.get('prevention', ''),
                'pesticides': details.get('pesticides', ''),
                'image_url': f'/static/uploads/{filename}'
            }

            return jsonify(result)

        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/start_spray', methods=['POST'])
def start_spray():
    """API endpoint to start spraying"""
    try:
        data = request.get_json()
        duration = data.get('duration', 5000)  # Default 5 seconds

        # Start spraying in background
        start_spraying_async(duration)


        spray_rate = 30 
        estimated_amount = (duration / 1000.0) * spray_rate

        return jsonify({
            'success': True,
            'duration': duration,
            'estimated_amount': round(estimated_amount, 1),
            'message': 'Spraying started'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/iot_status')
def iot_status():
    """Get IoT connection status"""
    global iot_controller

    if iot_controller:
        return jsonify({
            'connected': iot_controller.is_connected(),
            'port': iot_controller.port if hasattr(iot_controller, 'port') else 'Unknown'
        })

    return jsonify({'connected': False, 'port': None})


# ==========================================
# BACKGROUND TASKS
# ==========================================
def update_sensor_data():
    global iot_controller, sensor_data

    while True:
        try:
            if iot_controller and iot_controller.is_connected():
                # Read sensor data from IoT
                data = iot_controller.read_sensors()

                if data:
                    sensor_data['soil_moisture'] = data.get('soil_moisture', 0)
                    sensor_data['temperature'] = data.get('temperature', 0)
                    sensor_data['humidity'] = data.get('humidity', 0)
                    sensor_data['connected'] = True
                    sensor_data['last_update'] = datetime.now().isoformat()
            else:
                sensor_data['connected'] = False

        except Exception as e:
            print(f"Error reading sensors: {e}")
            sensor_data['connected'] = False

        time.sleep(2)  # Update every 2 seconds


# ==========================================
# MAIN
# ==========================================
if __name__ == '__main__':
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        print(" Initializing IoT Controller..."),
        try:
            ports = ['COM3', 'COM4', 'COM5', 'COM7', 'COM11', 'COM13']
            iot_controller = IoTController(ports=ports, baudrate=9600)

            if iot_controller.is_connected():
                print(f" IoT connected on {iot_controller.port}")

                sensor_thread = threading.Thread(target=update_sensor_data, daemon=True)
                sensor_thread.start()
            else:
                print("⚠ IoT not connected. Running in simulation mode.")

        except Exception as e:
            print(f"⚠ IoT initialization error: {e}")
            print("Running in simulation mode.")

    # Run Flask app — use_reloader=False prevents the double-process issue entirely
    print(" Starting Flask server...")
    init_db()
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)