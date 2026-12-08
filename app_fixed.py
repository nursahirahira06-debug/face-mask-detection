import streamlit as st
import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_NAME = "prithivMLmods/Face-Mask-Detection"

st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷",
    layout="wide",
)


def check_opencv():
    """Pastikan Python memuat OpenCV yang benar."""
    required = ["cvtColor", "CascadeClassifier", "rectangle", "putText"]
    missing = [name for name in required if not hasattr(cv2, name)]

    if missing:
        module_path = getattr(cv2, "__file__", "tidak diketahui")
        raise RuntimeError(
            "Modul cv2 yang dimuat bukan instalasi OpenCV lengkap. "
            f"Atribut yang tidak tersedia: {', '.join(missing)}. "
            f"Lokasi modul: {module_path}. "
            "Pastikan requirements.txt hanya memasang "
            "opencv-python-headless dan lakukan reboot/redeploy aplikasi."
        )

    if not hasattr(cv2, "data") or not hasattr(cv2.data, "haarcascades"):
        raise RuntimeError(
            "Data Haar Cascade tidak tersedia pada instalasi OpenCV ini."
        )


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

    # Pemetaan label mengikuti susunan kelas yang digunakan pada kode awal.
    labels = ["Masker terdeteksi", "Tidak memakai masker"]
    idx = int(np.argmax(probabilities))
    return labels[idx], float(probabilities[idx])


def analyze_image(image_pil):
    check_opencv()

    image_rgb = np.array(image_pil.convert("RGB"))
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    cascade_path = (
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError(
            "File Haar Cascade gagal dimuat. Periksa instalasi OpenCV."
        )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    processor, model = load_model()
    result_img = image_rgb.copy()
    results = []

    # Jika wajah tidak ditemukan, model mencoba mengklasifikasikan gambar penuh.
    if len(faces) == 0:
        label, confidence = classify_face(image_rgb, processor, model)
        results.append({
            "label": label,
            "confidence": confidence,
            "box": None,
            "fallback": True,
        })
        return result_img, results, False

    for (x, y, w, h) in faces:
        crop = image_rgb[y:y + h, x:x + w]
        label, confidence = classify_face(crop, processor, model)

        color = (0, 180, 0) if label == "Masker terdeteksi" else (220, 40, 40)
        cv2.rectangle(result_img, (x, y), (x + w, y + h), color, 3)

        text = f"{label}: {confidence * 100:.1f}%"
        cv2.putText(
            result_img,
            text,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        results.append({
            "label": label,
            "confidence": confidence,
            "box": (int(x), int(y), int(w), int(h)),
            "fallback": False,
        })

    return result_img, results, True


st.title("😷 Face Mask Detection System")
st.caption(
    "Aplikasi Computer Vision untuk mendeteksi penggunaan masker pada gambar."
)

with st.sidebar:
    st.header("Tentang aplikasi")
    st.write(
        "Menggunakan OpenCV untuk mendeteksi wajah dan model AI "
        "image-classification untuk mengklasifikasikan masker."
    )
    st.info(
        "Hasil bersifat demonstrasi akademik dan dapat keliru pada "
        "pencahayaan, pose, atau gambar tertentu."
    )
    source = st.radio(
        "Pilih input gambar",
        ["Upload gambar", "Ambil dari kamera"],
        index=0,
    )

uploaded_file = (
    st.file_uploader(
        "Upload foto (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )
    if source == "Upload gambar"
    else None
)
camera_image = (
    st.camera_input("Ambil foto menggunakan kamera")
    if source == "Ambil dari kamera"
    else None
)

image_pil = None
try:
    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert("RGB")
    elif camera_image is not None:
        image_pil = Image.open(camera_image).convert("RGB")
except Exception as exc:
    st.error(f"Gambar tidak dapat dibuka: {exc}")

if image_pil is not None:
    left, right = st.columns(2)

    with left:
        st.subheader("Gambar input")
        st.image(image_pil, use_container_width=True)

    with st.spinner("AI sedang menganalisis gambar..."):
        try:
            annotated, results, face_detected = analyze_image(image_pil)

            with right:
                st.subheader("Hasil deteksi")
                st.image(annotated, use_container_width=True)

            st.divider()
            st.subheader("Ringkasan")

            if not face_detected:
                st.warning(
                    "Wajah tidak terdeteksi oleh OpenCV. Model mencoba "
                    "mengklasifikasikan gambar penuh; hasil ini kurang "
                    "dapat diandalkan."
                )

            mask_count = sum(
                item["label"] == "Masker terdeteksi" for item in results
            )
            no_mask_count = len(results) - mask_count

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Jumlah objek dianalisis", len(results))
            metric2.metric("Masker", mask_count)
            metric3.metric("Tanpa masker", no_mask_count)

            for index, item in enumerate(results, start=1):
                message = (
                    f"Objek {index}: {item['label']} — "
                    f"confidence {item['confidence'] * 100:.2f}%"
                )
                if item["label"] == "Masker terdeteksi":
                    st.success(message)
                else:
                    st.error(message)

        except Exception as exc:
            st.error("Terjadi kesalahan saat memuat model atau menganalisis gambar.")
            st.exception(exc)
else:
    st.markdown("### Cara menggunakan")
    st.markdown(
        "1. Pilih upload gambar atau kamera di panel kiri.\n"
        "2. Masukkan foto wajah.\n"
        "3. Tunggu proses analisis selesai.\n"
        "4. Lihat hasil label dan confidence."
    )

st.markdown("---")
st.caption(
    "Proyek Pemrograman Visual II | Python · Streamlit · OpenCV · "
    "Hugging Face Transformers"
)
