#!/usr/bin/env python3
"""Check that photos in known_faces/ match their IIN embeddings."""

from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from security import resolve_face_providers


def main() -> None:
    folder = Path("known_faces")
    providers, backend = resolve_face_providers("auto")
    print(f"Backend: {backend}\n")

    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0, det_size=(640, 640))

    entries: list[tuple[str, str, np.ndarray]] = []
    for path in sorted(folder.glob("*.*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        iin = path.stem.split("_")[0]
        img = cv2.imread(str(path))
        if img is None:
            print(f"FAIL read: {path.name}")
            continue
        faces = app.get(img)
        if not faces:
            print(f"FAIL no face: {path.name}")
            continue
        emb = faces[0].normed_embedding
        entries.append((iin, path.name, emb))
        print(f"OK  {path.name} -> IIN {iin}")

    print("\nSimilarity matrix (1.0 = identical):")
    for i, (iin_a, name_a, emb_a) in enumerate(entries):
        for j, (iin_b, name_b, emb_b) in enumerate(entries):
            if j < i:
                continue
            sim = float(np.dot(emb_a, emb_b))
            tag = "same person" if iin_a == iin_b else "different"
            print(f"  {name_a} vs {name_b}: {sim:.3f} ({tag})")

    print("\nTip: live webcam match usually needs sim >= 0.35-0.42")
    print("Run: python security.py --debug-face --face-threshold 0.35")


if __name__ == "__main__":
    main()
