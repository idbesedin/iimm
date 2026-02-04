import os
import csv
import pickle
import numpy as np
import faiss
from tqdm import tqdm
from deepface import DeepFace

MODEL_NAME = "Facenet512"
DETECTOR = "opencv"

def read_csv(csv_path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        reader = csv.DictReader(f, dialect=dialect)

        rows = []
        for r in reader:
            clean = {}
            for k, v in r.items():
                if k is None:
                    continue
                k = k.strip()
                if isinstance(v, str):
                    v = v.strip()
                clean[k] = v
            rows.append(clean)
        return rows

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

def build_index(images_dir, csv_path, db_dir="db"):
    os.makedirs(db_dir, exist_ok=True)

    rows = read_csv(csv_path)
    if not rows:
        raise RuntimeError("CSV пустой или не прочитался")

    print("CSV columns:", list(rows[0].keys()))

    embs = []
    meta = []

    for r in tqdm(rows, desc="Embedding"):
        fn = (
            r.get("filename")
            or r.get("file")
            or r.get("image")
            or r.get("img")
            or r.get("path")
        )

        if not fn:
            print("skip (no filename):", r)
            continue

        img_path = os.path.join(images_dir, fn)
        if not os.path.exists(img_path):
            print(f"skip (file not found): {fn}")
            continue

        try:
            e = get_embedding(img_path)
        except Exception:
            print(f"skip (no face): {fn}")
            continue

        embs.append(e)
        meta.append({
            "id": int(r.get("id", -1)),
            "name": r.get("name", "UNKNOWN"),
            "source": r.get("source", ""),
            "origin_url": r.get("origin_url", ""),
            "filename": fn,
            "path": img_path
        })

    if not embs:
        raise RuntimeError("Не удалось извлечь ни одного эмбеддинга")

    X = np.vstack(embs).astype(np.float32)
    dim = X.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(X)

    faiss.write_index(index, os.path.join(db_dir, "faces.index"))
    with open(os.path.join(db_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"OK: сохранено {len(meta)} эмбеддингов, dim={dim}")
    print("FAISS база построена")

def search(query_img, db_dir="db", topk=10):
    index = faiss.read_index(os.path.join(db_dir, "faces.index"))
    with open(os.path.join(db_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    q = get_embedding(query_img).reshape(1, -1).astype(np.float32)
    sims, ids = index.search(q, topk)

    results = []
    for sim, idx in zip(sims[0], ids[0]):
        if idx < 0:
            continue
        m = meta[idx]
        results.append({
            "id": m["id"],
            "name": m["name"],
            "source": m["source"],
            "filename": m["filename"],
            "origin_url": m["origin_url"],
            "cosine_sim": float(sim),
            "cosine_dist": float(1.0 - sim),
        })
    return results

def best_person(results):
    best = {}
    for r in results:
        pid = r["id"]
        if pid not in best or r["cosine_sim"] > best[pid]["cosine_sim"]:
            best[pid] = r
    return sorted(best.values(), key=lambda x: x["cosine_sim"], reverse=True)

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--images", type=str, default="hse_faces_miem")
    p.add_argument("--csv", type=str, default="staff_photo.csv")
    p.add_argument("--db", type=str, default="db")
    p.add_argument("--query", type=str)
    p.add_argument("--topk", type=int, default=10)
    args = p.parse_args()

    if args.build:
        build_index(args.images, args.csv, args.db)

    if args.query:
        res = search(args.query, args.db, args.topk)

        if not res:
            print("Совпадений не найдено")
            raise SystemExit

        print("\nTOP совпадений:")
        for r in res:
            print(
                f'{r["name"]} | id={r["id"]} | src={r["source"]} | '
                f'dist={r["cosine_dist"]:.4f} | sim={r["cosine_sim"]:.4f}'
            )

        best = best_person(res)[0]
        print("\nBEST PERSON:")
        print(
            f'{best["name"]} (id={best["id"]})\n'
            f'cosine_dist={best["cosine_dist"]:.4f}\n'
            f'cosine_sim={best["cosine_sim"]:.4f}'
        )
