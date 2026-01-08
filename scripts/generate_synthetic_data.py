import argparse, os, json
import numpy as np
import soundfile as sf

def synth_tone(sr=22050, dur=2.0, f0=440.0, noise=0.01):
    t = np.linspace(0, dur, int(sr*dur), endpoint=False)
    y = 0.2*np.sin(2*np.pi*f0*t) + noise*np.random.randn(len(t))
    return y.astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_train", type=int, default=64)
    ap.add_argument("--n_val", type=int, default=16)
    ap.add_argument("--n_test", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta = []
    def gen(split, n):
        for i in range(n):
            f0 = np.random.choice([220, 330, 440, 550, 660])
            y = synth_tone(f0=f0)
            fn = f"{split}_{i:04d}.wav"
            path = os.path.join(args.out_dir, fn)
            sf.write(path, y, 22050)
            skill = int(np.random.choice([0,1,2]))
            emotion = int(np.random.choice([0,1,2,3]))
            tech0 = float(np.random.uniform(0, 1))
            tech1 = float(np.random.uniform(0, 1))
            meta.append({"split":split, "audio_path":path, "skill_label":skill, "emotion_label":emotion, "tech_0":tech0, "tech_1":tech1})
    gen("train", args.n_train)
    gen("val", args.n_val)
    gen("test", args.n_test)

    with open(os.path.join(args.out_dir, "metadata.jsonl"), "w", encoding="utf-8") as f:
        for r in meta:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
