from flask import Flask, request, jsonify
from ultralytics import YOLO
from PIL import Image
import io
import base64

app = Flask(__name__)
model = YOLO("best.pt")

@app.route("/", methods=["GET"])
def root():
    return "API YOLO11s funcionando en Render!"

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No se envió ninguna imagen"}), 400

    image_file = request.files["image"]
    image = Image.open(image_file.stream)

    results = model(image)

    # Imagen con cajas
    img = results[0].plot()
    img_pil = Image.fromarray(img)

    # Convertir a base64
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()

    return jsonify({
        "detecciones": results[0].boxes.xyxy.tolist(),
        "image_base64": img_b64
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
