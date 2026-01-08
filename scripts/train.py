import argparse, yaml, os
from music_ed_cnnlstm.train_loop import train_from_config

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ckpt = train_from_config(cfg)
    print("Best checkpoint:", ckpt)

if __name__ == "__main__":
    main()
