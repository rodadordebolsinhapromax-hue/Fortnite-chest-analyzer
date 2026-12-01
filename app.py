import io
import tempfile
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Fortnite Chest Analyzer",
    page_icon="🧰",
    layout="centered",
)

st.markdown("""
<style>
.stApp {background: #10141c; color: #e5e7eb;}
h1, h2, h3 {color: #ffffff;}
div[data-testid="stMetric"] {
    background: #1a2230; border: 1px solid #293548;
    padding: 14px; border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("🧰 Fortnite Auto Chest Analyzer")
st.caption("Análise de capturas de tela com um modelo YOLO treinado")

st.info(
    "Este é um analisador visual independente. Ele analisa imagens enviadas por você; "
    "não lê a memória do Fortnite, não injeta código no jogo e não controla partidas."
)

if "history" not in st.session_state:
    st.session_state.history = []

st.header("1. Carregar o modelo")
model_file = st.file_uploader(
    "Envie seu modelo YOLO treinado (.pt)",
    type=["pt"],
    help="O modelo precisa reconhecer a classe chest (baú) ou outra classe de sua escolha."
)

st.header("2. Escolher uma captura de tela")
image_file = st.file_uploader(
    "Envie uma imagem do Fortnite",
    type=["png", "jpg", "jpeg", "webp", "bmp"],
)

confidence = st.slider("Confiança mínima", 0.05, 0.95, 0.50, 0.05)
image_size = st.select_slider("Tamanho de análise", options=[320, 480, 640, 800, 1024], value=640)

if st.button("🔎 Analisar imagem", type="primary", use_container_width=True):
    if model_file is None:
        st.error("Envie primeiro seu modelo YOLO (.pt).")
    elif image_file is None:
        st.error("Envie uma captura de tela para analisar.")
    else:
        try:
            with st.spinner("Carregando modelo e analisando imagem..."):
                # Carrega o modelo enviado em um arquivo temporário.
                with tempfile.NamedTemporaryFile(suffix=".pt", delete=True) as tmp:
                    tmp.write(model_file.getvalue())
                    tmp.flush()
                    model = YOLO(tmp.name)

                    pil_image = Image.open(io.BytesIO(image_file.getvalue())).convert("RGB")
                    rgb = np.array(pil_image)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                    results = model.predict(
                        source=bgr,
                        conf=confidence,
                        imgsz=image_size,
                        verbose=False,
                    )

                detections = []
                annotated = bgr.copy()

                for result in results:
                    names = result.names
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        score = float(box.conf[0])
                        class_id = int(box.cls[0])
                        class_name = names.get(class_id, str(class_id))
                        detections.append({
                            "Classe": str(class_name),
                            "Confiança": score,
                            "X": x1,
                            "Y": y1,
                            "Largura": x2 - x1,
                            "Altura": y2 - y1,
                        })
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (55, 217, 150), 2)
                        cv2.putText(
                            annotated, f"{class_name} {score:.0%}",
                            (x1, max(22, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (55, 217, 150), 2,
                            cv2.LINE_AA,
                        )

                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                count = len(detections)
                avg = sum(d["Confiança"] for d in detections) / count if count else 0.0

                st.session_state.latest_image = annotated_rgb
                st.session_state.latest_detections = detections
                st.session_state.history.insert(0, {
                    "Data": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                    "Imagem": image_file.name,
                    "Detecções": count,
                    "Confiança média": f"{avg:.1%}",
                })
                st.session_state.history = st.session_state.history[:100]

            st.success("Análise concluída!")
        except Exception as exc:
            st.error(f"Não foi possível analisar a imagem: {exc}")

if "latest_image" in st.session_state:
    st.header("Resultado")
    detections = st.session_state.latest_detections
    count = len(detections)
    avg = sum(d["Confiança"] for d in detections) / count if count else 0.0

    c1, c2 = st.columns(2)
    c1.metric("Baús/objetos detectados", count)
    c2.metric("Confiança média", f"{avg:.1%}" if count else "—")

    st.image(st.session_state.latest_image, caption="Imagem analisada", use_container_width=True)

    if detections:
        st.subheader("Detalhes das detecções")
        st.dataframe(
            [{
                "Classe": d["Classe"],
                "Confiança": f'{d["Confiança"]:.1%}',
                "Coordenadas X/Y": f'{d["X"]}, {d["Y"]}',
                "Dimensões": f'{d["Largura"]} × {d["Altura"]}',
            } for d in detections],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning("Nenhum objeto foi detectado. Confira se o modelo foi treinado para suas imagens.")

    buffer = io.BytesIO()
    Image.fromarray(st.session_state.latest_image).save(buffer, format="PNG")
    st.download_button(
        "⬇️ Baixar imagem com marcações",
        data=buffer.getvalue(),
        file_name="analise_baus.png",
        mime="image/png",
        use_container_width=True,
    )

if st.session_state.history:
    st.header("Histórico desta sessão")
    st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)
