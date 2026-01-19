from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
from Segmentation import segment_and_save

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"



app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ================= CNN MODEL =================
class CancerClassifierCNN(nn.Module):
    def __init__(self):
        super(CancerClassifierCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# Load trained model
model = CancerClassifierCNN()
model.load_state_dict(torch.load("cancer_classifier.pth", map_location=torch.device('cpu')))
model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# ================= ROUTES =================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None

    uploaded_image = None
    preprocessed_image = None
    mask_image = None
    boxed_image = None
    masked_image = None
    final_image = None
    segmented_image = None

    if request.method == "POST":
        file = request.files["image"]

        if file and file.filename != "":
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            base_name = os.path.splitext(file.filename)[0]

            results = segment_and_save(
                filepath,
                app.config["RESULT_FOLDER"],
                base_name
            )

            if results is None:
                return render_template("index.html", error="Segmentation failed")

            # CNN prediction
            image = Image.open(results["final"]).convert("RGB")
            image = transform(image).unsqueeze(0)

            with torch.no_grad():
                prob = model(image).item()

            if prob > 0.5:
                result = "Benign"
                confidence = prob * 100
            else:
                result = "Malignant"
                confidence = (1 - prob) * 100

            uploaded_image = filepath.replace("static/", "/static/")
            preprocessed_image = results["preprocessed"].replace("static/", "/static/")
            mask_image = results["mask"].replace("static/", "/static/")
            boxed_image = results["boxed"].replace("static/", "/static/")
            masked_image = results["masked"].replace("static/", "/static/")
            final_image = results["final"].replace("static/", "/static/")
            segmented_image = final_image


    return render_template(
        "index.html",
        uploaded_image=uploaded_image,
        preprocessed_image=preprocessed_image,
        segmented_image=segmented_image,
        mask_image=mask_image,
        boxed_image=boxed_image,
        masked_image=masked_image,
        final_image=final_image,
        result=result,
        confidence=confidence
    )



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
