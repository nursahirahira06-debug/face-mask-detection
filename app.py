import streamlit as st
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_NAME = "prithivMLmods/Face-Mask-Detection"

st.set_page_config(page_title="Face Mask Detection", page_icon="😷", layout="wide")

@st.cache_resource
def load_model():
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = SiglipForImageClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return processor, model


def classify_face(face_rgb, processor, model):
    inputs = processor(images=Image.fromarray(face_rgb), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    # Label mapping documented by the selected Hugging Face model
    labels = ["Masker terdeteksi", "Tidak memakai masker"]
    idx = int(np.argmax(probabilities))
    return labels[idx], float(probabilities[idx]), probabilities


def analyze_image(image_pil):
    processor, model = load_model()
    image_rgb = np.array(image_pil.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    result_img = image_rgb.copy()
    results = []
    # If no face is found, classify the uploaded image as a fallback and explain it.
    if len(faces) == 0:
        label, confidence, probs = classify_face(image_rgb, processor, model)
        results.append({"label": label, "confidence": confidence, "box": None, "fallback": True})
        return result_img, results, False
    for (x, y, w, h) in faces:
        crop = image_rgb[y:y+h, x:x+w]
        label, confidence, probs = classify_face(crop, processor, model)
        color = (0, 180, 0) if label == "Masker terdeteksi" else (220, 40, 40)
        cv2.rectangle(result_img, (x, y), (x+w, y+h), color, 3)
        text = f"{label}: {confidence*100:.1f}%"
        cv2.putText(result_img, text, (x, max(y-10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        results.append({"label": label, "confidence": confidence, "box": (int(x), int(y), int(w), int(h)), "fallback": False})
    return result_img, results, True


st.title("😷 Face Mask Detection System")
st.caption("Aplikasi Computer Vision untuk mendeteksi penggunaan masker pada gambar.")
with st.sidebar:
    st.header("Tentang aplikasi")
    st.write("Menggunakan OpenCV untuk mendeteksi wajah dan model AI image-classification untuk mengklasifikasikan masker.")
    st.info("Hasil bersifat demonstrasi akademik dan dapat keliru pada pencahayaan, pose, atau gambar tertentu.")
    source = st.radio("Pilih input gambar", ["Upload gambar", "Ambil dari kamera"], index=0)

file = st.file_uploader("Upload foto (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"]) if source == "Upload gambar" else None
camera = st.camera_input("Ambil foto menggunakan kamera") if source == "Ambil dari kamera" else None
image_pil = None
if file is not None:
    image_pil = Image.open(file).convert("RGB")
elif camera is not None:
    image_pil = Image.open(camera).convert("RGB")

if image_pil is not None:
    left, right = st.columns(2)
    with left:
        st.subheader("Gambar input")
        st.image(image_pil, use_container_width=True)
    with st.spinner("AI sedang menganalisis gambar…"):
        try:
            annotated, results, face_detected = analyze_image(image_pil)
            with right:
                st.subheader("Hasil deteksi")
                st.image(annotated, use_container_width=True)
            st.divider()
            st.subheader("Ringkasan")
            if not face_detected:
                st.warning("Wajah tidak terdeteksi oleh OpenCV. Model tetap mencoba mengklasifikasikan gambar penuh; hasil ini kurang dapat diandalkan.")
            mask_count = sum(r["label"] == "Masker terdeteksi" for r in results)
            no_mask_count = len(results) - mask_count
            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah objek dianalisis", len(results))
            m2.metric("Masker", mask_count)
            m3.metric("Tanpa masker", no_mask_count)
            for i, item in enumerate(results, start=1):
                if item["label"] == "Masker terdeteksi":
                    st.success(f"Objek {i}: {item['label']} — confidence {item['confidence']*100:.2f}%")
                else:
                    st.error(f"Objek {i}: {item['label']} — confidence {item['confidence']*100:.2f}%")
        except Exception as e:
            st.error("Terjadi kesalahan saat memuat model atau menganalisis gambar.")
            st.exception(e)
else:
    st.markdown("### Cara menggunakan")
    st.markdown("1. Pilih upload gambar atau kamera di panel kiri.\n2. Masukkan foto wajah.\n3. Tekan/ambil gambar dan tunggu analisis.\n4. Lihat hasil label dan confidence di bagian hasil.")

st.markdown("---")
st.caption("Proyek Pemrograman Visual II | Python · Streamlit · OpenCV · Hugging Face Transformers")
