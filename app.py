import os
import uuid
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, render_template, url_for

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Model definition (must match training) ───────────────────────────────
class GenderAgeVGG16(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=None)
        self.features  = vgg.features
        self.avgpool   = nn.AdaptiveAvgPool2d((1, 1))
        self.shared_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
        )
        self.gender_head = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())
        self.age_head    = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.shared_fc(x)
        return self.gender_head(x).squeeze(1), self.age_head(x).squeeze(1)

# Load model with error handling
try:
    model = GenderAgeVGG16().to(DEVICE)
    model.load_state_dict(torch.load('model.pth', map_location=DEVICE))
    model.eval()
    print(f"✅ Model loaded successfully on {DEVICE}")
except FileNotFoundError:
    print("❌ model.pth not found! Make sure the model file is in the correct directory.")
    model = None
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', result=False)

@app.route('/predict', methods=['POST'])
def predict():
    # Check if model is loaded
    if model is None:
        return render_template('index.html', result=False, error='Model not loaded. Please check server logs.')
    
    if 'file' not in request.files:
        return render_template('index.html', result=False, error='No file uploaded.')

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', result=False, error='Please select a file.')

    # Validate file extension
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions:
        return render_template('index.html', result=False, error='Invalid file type. Please upload JPG, PNG, or WEBP.')

    # Use UUID filename to avoid caching issues with same-named files
    filename = f"{uuid.uuid4().hex}{ext if ext else '.jpg'}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        # Preprocess
        img = Image.open(filepath).convert('RGB')
        tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            gender_prob, age_norm = model(tensor)

        gender_label = 'Male' if gender_prob.item() >= 0.5 else 'Female'
        gender_conf = gender_prob.item() if gender_label == 'Male' else 1 - gender_prob.item()
        age_pred = round(age_norm.item() * 80)

        # ✅ Use url_for so the browser can actually load the image
        img_url = url_for('static', filename=f'uploads/{filename}')

        return render_template('index.html',
        result=True,
        gender=gender_label,
        confidence=f'{gender_conf * 100:.1f}',  # This is a string with %
        confidence_raw=gender_conf * 100,  # Add this - raw number without %
        age=age_pred,
        img_url=img_url,
    )
    except Exception as e:
        # Clean up the uploaded file if there's an error
        if os.path.exists(filepath):
            os.remove(filepath)
        return render_template('index.html', result=False, error=f'Error processing image: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True, port=5000)