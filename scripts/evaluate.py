import argparse, yaml, json
from music_ed_cnnlstm.eval_loop import evaluate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    manifest = cfg["data"].get("test_manifest")
    metrics = evaluate(args.checkpoint, manifest, batch_size=int(cfg["train"]["batch_size"]))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
