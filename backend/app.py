from flask import Flask, request, jsonify, send_from_directory
import os
from model import load_model, predict
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Frontend (5173) erişebilsin

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

print(" Model yükleniyor...")
model = load_model()
print(" Model hazır!")

@app.route("/")
def home():
    return "Flask backend çalışıyor!"

@app.route("/predict", methods=["POST"])
def predict_route():
    print("/predict endpoint çağrıldı")

    if "file" not in request.files:
        print("Dosya bulunamadı")
        return jsonify({"error": "Dosya bulunamadı!"}), 400

    file = request.files["file"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    print(f"Dosya kaydedildi: {filepath}")

    try:
        mask_path, overlay_path = predict(model, filepath, RESULT_FOLDER)
        print(f"Tahmin tamamlandı: {mask_path}, {overlay_path}")

        return jsonify({
            "mask": f"/{mask_path.replace(os.sep, '/')}",
            "overlay": f"/{overlay_path.replace(os.sep, '/')}"
        })
    except Exception as e:
        print(f"Predict sırasında hata: {str(e)}")
        return jsonify({"error": str(e)}), 500

# İndir tuşu düzgün çalışsın diye as_attachment=True EKLENDİ.
@app.route("/static/results/<path:filename>")
def serve_results(filename):
    return send_from_directory(
        RESULT_FOLDER,
        filename,
        as_attachment=True
    )

if __name__ == "__main__":
    print("Flask server başlatılıyor...")
    app.run(host="127.0.0.1", port=5000, debug=True)
















# #----------------------------------------------------------------------

# # GÜN 1

# from flask import Flask, jsonify
# from flask_cors import CORS
# import os
# from model import load_model

# app = Flask(__name__)
# CORS(app)  # Frontend (5173) erişebilsin

# UPLOAD_FOLDER = "uploads"
# RESULT_FOLDER = "static/results"
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# os.makedirs(RESULT_FOLDER, exist_ok=True)

# # Model yükleniyor
# print("Model yükleniyor...")
# model = load_model()
# print("Model hazır!")

# @app.route("/")
# def home():
#     return "Flask backend çalışıyor!"

# if __name__ == "__main__":
#     print("Flask server başlatılıyor...")
#     app.run(host="127.0.0.1", port=5000, debug=True)
