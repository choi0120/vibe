import io
import os
import librosa
import numpy as np
import torch
from PIL import Image
from scipy.signal import butter, filtfilt
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from models import get_model
from transforms import get_transforms

EMOTIONS = [
    "정상 (배가 고파요)",
    "불안 (환경/분리불안)",
    "정상 (놀고 싶어요)",
    "경계 (외부 자극)",
    "소리가 잘 들리지 않아요 (재녹음 권장)"
]

MODEL_NAME = "MyModel"
IN_CHANNELS = 3
NUM_CLASSES = 4
DATASET_NAME = "BreedVoice"

model = get_model(
    MODEL_NAME,
    num_classes=NUM_CLASSES,
    in_channels=IN_CHANNELS,
)
weights_path = "weights/best_model.pth"
if os.path.exists(weights_path):
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    print(f"✅ 학습된 가중치 로드 완료: {weights_path}")
model.eval()

transform = get_transforms(DATASET_NAME, is_train=False)

app = FastAPI(title="BreedVoice AI Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def apply_bandpass_filter(audio, sr, lowcut=200.0, highcut=8000.0, order=5):
    nyq = 0.5 * sr
    low = max(lowcut / nyq, 0.01)
    high = min(highcut / nyq, 0.99)
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, audio).astype(np.float32)


def process_audio_bytes(audio_bytes: bytes, breed_type: str, sr=22050, duration=3.0):
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)

    rms_energy = np.sqrt(np.mean(y**2))
    if rms_energy < 0.008:
        return None, True

    target_length = int(sr * duration)
    if len(y) < target_length:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')
    elif len(y) > target_length:
        peak_idx = np.argmax(np.abs(y))
        start_idx = max(0, min(peak_idx - target_length // 2, len(y) - target_length))
        y = y[start_idx:start_idx + target_length]

    y = apply_bandpass_filter(y, sr, lowcut=200.0, highcut=8000.0)
    if breed_type == "small":
        y = librosa.effects.preemphasis(y)

    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128
    )
    log_mel = librosa.power_to_db(mel_spec, ref=np.max)

    norm_spec = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-6)
    img_np = (norm_spec * 255).astype(np.uint8)
    image = Image.fromarray(img_np).convert("RGB")

    tensor = transform(image).unsqueeze(0)
    return tensor, False

@app.get("/", response_class=HTMLResponse)
def root():
    if os.path.exists("index.html"):
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>index.html 파일이 없습니다.</h1>"


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...), breed_type: str = Form("small")
):
    try:
        audio_bytes = await file.read()
        input_tensor, is_silent = process_audio_bytes(audio_bytes, breed_type)

        if is_silent:
            return {
                "status": "success",
                "breed_type": breed_type,
                "top_emotion": "소리가 잘 들리지 않아요 (재녹음 권장)",
                "confidence": 100.0
            }

        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1).numpy()[0]
            print(f"📊 클래스별 예측 확률: {np.round(probs * 100, 2)}")

        top_idx = int(np.argmax(probs))
        confidence = round(float(probs[top_idx] * 100), 1)

        return {
            "status": "success",
            "breed_type": breed_type,
            "top_emotion": EMOTIONS[top_idx],
            "confidence": confidence
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    print("🚀 BreedVoice AI 서버 재가동")
    uvicorn.run(app, host="127.0.0.1", port=8000)