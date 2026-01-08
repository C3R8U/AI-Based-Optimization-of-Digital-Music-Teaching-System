import argparse, os
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Path to MedleyDB 2.0 Audio root (already downloaded by user)")
    ap.add_argument("--out_dir", default="manifests")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # This is a lightweight placeholder that scans for wav files.
    wavs = []
    for root, _, files in os.walk(args.data_root):
        for fn in files:
            if fn.lower().endswith(".wav"):
                wavs.append(os.path.join(root, fn))
    df = pd.DataFrame({"audio_path": wavs})
    df.to_csv(os.path.join(args.out_dir, "medleydb_all.csv"), index=False)
    print("Found wav:", len(wavs))

if __name__ == "__main__":
    main()
