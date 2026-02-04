import os
import pickle
import numpy as np
import faiss
import streamlit as st
from PIL import Image
from deepface import DeepFace

MODEL_NAME = "Facenet512"
DETECTOR = "opencv"

def get_embedding(img_path):
    reps = DeepFace.represent(
        img_path=img_path,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR,
        enforce_detection=True,
        align=True,
        normalization="base",
    )
    emb = np.array(reps[0]["embedding"], dtype=np.float32)
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    return emb

@st.cache_resource
def load_db(db_dir):
    index_path = os.path.join(db_dir, "faces.index")
    meta_path = os.path.join(db_dir, "meta.pkl")
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, None

    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta

def search(index, meta, query_img_path, topk):
    q = get_embedding(query_img_path).reshape(1, -1).astype(np.float32)
    sims, ids = index.search(q, topk)

    results = []
    for sim, idx in zip(sims[0], ids[0]):
        if idx < 0:
            continue
        m = meta[idx]
        cosine_sim = float(sim)
        cosine_dist = float(1.0 - cosine_sim)
        results.append({
            "id": m.get("id", -1),
            "name": m.get("name", "UNKNOWN"),
            "source": m.get("source", ""),
            "filename": m.get("filename", ""),
            "path": m.get("path", ""),
            "origin_url": m.get("origin_url", ""),
            "cosine_sim": cosine_sim,
            "cosine_dist": cosine_dist,
        })
    return results

def best_person(results):
    best = {}
    for r in results:
        pid = r["id"]
        if pid not in best or r["cosine_sim"] > best[pid]["cosine_sim"]:
            best[pid] = r
    return sorted(best.values(), key=lambda x: x["cosine_sim"], reverse=True)

st.set_page_config(page_title="MIEM Face Search (FAISS)", layout="wide")
st.title("Поиск лиц (эмбеддинги + FAISS)")

with st.sidebar:
    db_dir = st.text_input("Папка базы (db)", value="db")
    topk = st.slider("Top-K", 1, 20, 10)
    unknown_thr = st.slider("Порог UNKNOWN (cosine_dist)", 0.10, 0.80, 0.35, 0.01)

index, meta = load_db(db_dir)

if index is None:
    st.error(f"Не найдена база в папке: {db_dir}. Сначала запусти build: `python face_faiss_miem.py --build`")
    st.stop()

uploaded = st.file_uploader("Загрузи изображение (jpg/png)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Запрос", use_container_width=False, width=320)

    tmp_path = os.path.join(db_dir, "_query_tmp.jpg")
    img.save(tmp_path, quality=95)

    try:
        results = search(index, meta, tmp_path, topk=topk)
    except Exception as e:
        st.error(f"Ошибка при извлечении лица/эмбеддинга: {e}")
        st.stop()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not results:
        st.warning("Совпадения не найдены")
        st.stop()

    people = best_person(results)
    best = people[0]

    st.subheader("Лучший результат")
    if best["cosine_dist"] > unknown_thr:
        st.warning(f"UNKNOWN (слишком далеко): dist={best['cosine_dist']:.4f}, sim={best['cosine_sim']:.4f}")
    else:
        st.success(f"{best['name']} (id={best['id']})")
        st.write(f"source: {best['source']}")
        st.write(f"cosine_dist: {best['cosine_dist']:.4f}")
        st.write(f"cosine_sim: {best['cosine_sim']:.4f}")
        if best["origin_url"]:
            st.write(f"origin_url: {best['origin_url']}")

    st.subheader("Top-K ближайших (по изображениям)")
    for r in results:
        with st.container(border=True):
            cols = st.columns([2, 2, 2, 3])
            cols[0].write(f"**{r['name']}**")
            cols[1].write(f"id: {r['id']}")
            cols[2].write(f"src: {r['source']}")
            cols[3].write(f"dist={r['cosine_dist']:.4f}  sim={r['cosine_sim']:.4f}")

            if r["path"] and os.path.exists(r["path"]):
                try:
                    st.image(r["path"], caption=r["filename"], width=220)
                except Exception:
                    st.caption(r["filename"])
            else:
                st.caption(r["filename"])
else:
    st.info("Загрузи фото лица — покажу ближайших в FAISS.")
