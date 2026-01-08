import argparse, os, json
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Path to maestro-v3.0.0 directory")
    ap.add_argument("--out_dir", default="manifests")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta_json = os.path.join(args.data_root, "maestro-v3.0.0.json")
    with open(meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    rows = []
    for rec in meta:
        # rec includes 'audio_filename', 'midi_filename', 'split' in MAESTRO v3.0.0
        rows.append({
            "split": rec.get("split"),
            "audio_path": os.path.join(args.data_root, rec.get("audio_filename","")),
            "midi_path": os.path.join(args.data_root, rec.get("midi_filename","")),
        })
    df = pd.DataFrame(rows)
    for split in ["train","validation","test"]:
        sdf = df[df["split"]==split].copy()
        sdf.to_csv(os.path.join(args.out_dir, f"maestro_{split}.csv"), index=False)
    print("Wrote manifests to", args.out_dir)

if __name__ == "__main__":
    main()
