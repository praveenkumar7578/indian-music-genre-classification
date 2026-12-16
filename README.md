# Indian Music Genre Classification — Flask Web App

This app serves the trained model from the Milestone 2 Colab notebook. It uses the same audio pipeline: mono audio resampled to 22,050 Hz, 30-second pad/trim, 128-band log-mel spectrogram, ten non-overlapping 128-frame crops, training-set band normalisation, mean crop logits and softmax probabilities.

## 1. Export the trained model from Colab

Run the notebook through the best-model export cell. It should create:

- `export/best_model.pt`
- `export/config.json`

Download the entire `export` folder from Colab and place it in this project's `export/` folder. The `.pt` checkpoint includes the state dictionary, architecture config, class names and training normalisation statistics. The JSON stores the preprocessing configuration.

**Important:** this notebook export cell selects the best run by validation macro-F1. Do not rename or substitute a different checkpoint without also checking its configuration.

## 2. Install

Python 3.10 or 3.11 is recommended.

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `torch`/`torchvision` installation fails, install a mutually compatible pair from the official PyTorch installation selector, then run `pip install -r requirements.txt` again.

## 3. Run the Flask app

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser. Upload a WAV, MP3, FLAC, OGG or M4A recording (maximum 30 MB). The clip must contain at least 10 seconds of non-silent audio.

## 4. Testing evidence required for Milestone 3

Do not invent or estimate these results. Record them by running the app on the laptop and comparing with the notebook.

### Parity check
Choose three audio files. In the notebook, run the *same inference implementation* (same decoding, resampling, feature extraction, ten crops, normalisation and mean-logit calculation) and record the eight probabilities. Upload those exact files to Flask and record its probabilities. Compare each class to 2–3 decimal places. A difference may indicate preprocessing, library-version, checkpoint or crop-order mismatch.

### Unseen inputs
Use at least three recordings that were not present in the training/validation/test dataset. Record filename/source, predicted genre, confidence, and whether the result seems musically plausible. Do not call these ground-truth accuracy measurements unless independently labelled.

### Invalid input
Try a text/PDF file renamed as `.wav`, an unsupported extension, and an empty upload. Record the displayed message. The app should not crash.

### CPU latency
Run a prediction on the laptop CPU and record the displayed `CPU prediction time`. This includes feature extraction and model inference after the file has been saved. Repeat at least five times and report the median; first-run library initialisation may be slower.

### Evidence table template
| Test | Input | Notebook result | Flask result | Pass / notes |
|---|---|---|---|---|
| Parity 1 | `sample1.wav` | Fill from notebook | Fill from app | |
| Parity 2 | `sample2.wav` | Fill from notebook | Fill from app | |
| Parity 3 | `sample3.wav` | Fill from notebook | Fill from app | |
| Unseen 1 | `unseen1.wav` | N/A | Fill from app | |
| Unseen 2 | `unseen2.wav` | N/A | Fill from app | |
| Unseen 3 | `unseen3.wav` | N/A | Fill from app | |
| Invalid | `document.txt` | N/A | Error message | |
| CPU time | `sample1.wav` | N/A | Fill in ms | |

Take real screenshots of (1) the upload page and (2) a result page after running with your own model. Do not use illustrative/mock predictions as experimental evidence.

## 5. Architecture

```text
Browser (HTML/CSS)
       |
       v
Flask route (app.py)
  - validates extension and upload size
  - stores upload temporarily and removes it afterwards
       |
       v
Inference module (inference.py)
  - librosa audio decoding / resampling
  - log-mel preprocessing
  - ten crops + band normalisation
  - averaged logits -> softmax
       |
       v
Trained PyTorch model (export/best_model.pt)
       |
       v
HTML result: predicted class, probabilities and CPU time
```

## Limitations
This is a research/academic prototype, not a music rights, artist, song, raga or instrument identifier. It only predicts among the genres in the training labels. Softmax confidence is a model score, not a calibrated probability of correctness. Predictions on unfamiliar recordings can be unreliable.

For public deployment, disable debug mode (already disabled here), use a production WSGI server, add authentication/rate limits as appropriate, and configure upload storage securely.
