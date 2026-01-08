import argparse, os, json
import numpy as np
import pandas as pd
from tqdm import tqdm
from music_ed_cnnlstm.audio import load_audio, normalize_audio, trim_silence, logmel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--manifests_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.manifests_dir, exist_ok=True)

    rows = []
    meta_path = os.path.join(args.data_dir, "metadata.jsonl")
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    out_rows = {"train":[], "val":[], "test":[]}
    for r in tqdm(rows, desc="preprocess"):
        y, sr = load_audio(r["audio_path"], sr=22050, mono=True)
        y = trim_silence(normalize_audio(y))
        feat = logmel(y, sr=sr)
        feat_path = os.path.join(args.out_dir, os.path.basename(r["audio_path"]).replace(".wav",".npy"))
        np.save(feat_path, feat)
        out_rows[r["split"]].append({
            "feature_path": feat_path,
            "skill_label": r["skill_label"],
            "emotion_label": r["emotion_label"],
            "tech_0": r["tech_0"],
            "tech_1": r["tech_1"],
        })

    for split, items in out_rows.items():
        df = pd.DataFrame(items)
        df.to_csv(os.path.join(args.manifests_dir, f"synthetic_{split}.csv"), index=False)

if __name__ == "__main__":
    main()
