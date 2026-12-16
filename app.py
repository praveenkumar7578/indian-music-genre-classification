from pathlib import Path
import tempfile

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from inference import GenrePredictor, PredictionError

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
ALLOWED = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
MAX_BYTES = 30 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
UPLOAD_DIR.mkdir(exist_ok=True)
_predictor = None

def predictor():
    global _predictor
    if _predictor is None:
        _predictor = GenrePredictor(
            ROOT / "export" / "best_model.pt",
            ROOT / "export" / "config.json",
        )
    return _predictor

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template("index.html")

    audio = request.files.get("audio")
    if audio is None or not audio.filename:
        return render_template("index.html", error="Please select an audio file.")

    filename = secure_filename(audio.filename)
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED:
        return render_template(
            "index.html",
            error="Unsupported file type. Please upload WAV, MP3, FLAC, OGG or M4A.",
        )

    saved_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=UPLOAD_DIR, suffix=suffix, delete=False
        ) as temp:
            saved_path = Path(temp.name)
            audio.save(temp)

        result = predictor().predict(saved_path)
        return render_template("result.html", result=result, filename=filename)
    except (PredictionError, RuntimeError, ValueError, OSError) as exc:
        return render_template("index.html", error=str(exc))
    finally:
        if saved_path and saved_path.exists():
            saved_path.unlink()

@app.errorhandler(413)
def too_large(_error):
    return render_template(
        "index.html", error="File is too large. Maximum upload size is 30 MB."
    ), 413

if __name__ == "__main__":
    # Local development only. For deployment, use a production WSGI server.
    app.run(host="127.0.0.1", port=5000, debug=False)
