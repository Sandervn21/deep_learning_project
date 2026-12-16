"""Week 3, part 2: compare our CNNs with a general-purpose AI model (Claude API).

The same fixed subset of test images (20 per vehicle type = 200 images, 15 deg) is
classified by:
  - the Claude API with 4 prompts that give more and more information
      p1  minimal: "classify the object" (free answer)
      p2  the 10 possible labels
      p3  labels + explanation of radar images and of each vehicle (JSON answer)
      p4  as p3 + ONE labelled example image per vehicle type (one-shot).
          The examples are exactly the images used to train the K=1 few-shot CNN
          (results/fewshot_k1_s0.json), so both get the same labelled data.
  - our CNNs (e.g. the full A-ConvNets and the K=1 few-shot model)

Run from the project folder:
    python src/api_compare.py --dry-run          # make images + show prompts, no API calls
    export ANTHROPIC_API_KEY=...                 # your key from the Claude Console
    python src/api_compare.py --prompts p1       # pilot: --limit 20 for a 20-image test
    python src/api_compare.py                    # all prompts on the 200 images
    python src/api_compare.py --score-only --cnn models/aconvnet_afrl.keras \
        models/aconvnet_fewshot_k1_s0.keras      # score everything, no new API calls

Answers are saved as they come in (results/api_responses_<prompt>.jsonl), so a run
that stops halfway can simply be started again: images already answered are skipped.
Images: by default the MSTAR JPGs cut exactly like our CNN gets them (centre 88x88);
--images original sends them uncut. Make both with: python src/export_api_images.py --crop Both stay in data/ (not on GitHub).

Requires: pip install anthropic pillow
"""
import argparse
import base64
import io
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/mstar_afrl.npz")
ap.add_argument("--model", default="claude-sonnet-5-5", help="Claude API model id")
ap.add_argument("--prompts", nargs="+", default=["p1", "p2", "p3", "p4"])
ap.add_argument("--per-class", type=int, default=20)
ap.add_argument("--limit", type=int, default=None, help="only the first N images (pilot)")
ap.add_argument("--fewshot-json", default="results/fewshot_k1_s0.json",
                help="which images to use as the one-shot examples in p4")
ap.add_argument("--cnn", nargs="*", default=[], help="Keras models to score on the same subset")
ap.add_argument("--price-in", type=float, default=2.0, help="USD per million input tokens")
ap.add_argument("--price-out", type=float, default=10.0, help="USD per million output tokens")
ap.add_argument("--images", choices=["crop88", "original", "log512"], default="crop88",
                help="crop88: the MSTAR JPGs cut exactly as our CNN gets them (88x88, centre); "
                     "original: the MSTAR JPGs as they are (both: run export_api_images.py --crop first); "
                     "log512: centre 88x88 on log scale, enlarged to 512")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--score-only", action="store_true")
args = ap.parse_args()

CROP, LO, SIZE_PX = 88, 20, 512
d = np.load(args.data)
X, y, split, names = d["X"], d["y"], d["split"], d["names"]
classes = [str(c) for c in d["classes"]]
OUT = Path("results"); OUT.mkdir(exist_ok=True)
IMG_DIR = Path("data/processed/api_images"); IMG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. fixed subset: 20 random test images per vehicle type (seed 0), saved once
# ---------------------------------------------------------------------------
subset_file = OUT / "api_subset.json"
if subset_file.exists():
    subset = json.load(open(subset_file))
else:
    rng = np.random.default_rng(0)
    te = np.where(split == "test")[0]
    idx = np.concatenate([np.sort(rng.choice(te[y[te] == c], args.per_class, replace=False))
                          for c in range(len(classes))])
    order = rng.permutation(len(idx))          # mixed order, so types are not in blocks
    subset = {"indices": idx[order].tolist(), "names": names[idx[order]].tolist(),
              "labels": [classes[i] for i in y[idx[order]]], "per_class": args.per_class}
    json.dump(subset, open(subset_file, "w"), indent=2)
sub_idx = np.array(subset["indices"])
if args.limit:
    sub_idx = sub_idx[:args.limit]
name_to_i = {n: i for i, n in enumerate(names)}


# ---------------------------------------------------------------------------
# 2. images for the API, see export_api_images.py. Default "crop88": the MSTAR JPG cut to
#    the same centre 88x88 the CNN sees. "original": uncut. "log512": log scale, enlarged.
# ---------------------------------------------------------------------------
def png_for(i):
    path = IMG_DIR / f"{i:05d}.png"
    if not path.exists():
        a = np.log10(X[i][LO:LO + CROP, LO:LO + CROP] + 1e-3)
        lo_, hi_ = np.percentile(a, [1, 99.8])
        a = np.clip((a - lo_) / (hi_ - lo_), 0, 1)
        Image.fromarray((a * 255).astype(np.uint8)).resize((SIZE_PX, SIZE_PX), Image.NEAREST).save(path)
    return path


ORIG_DIR = Path("data/processed/api_images_original")


def image_block(i):
    if args.images in ("original", "crop88"):
        path, media = ((ORIG_DIR / f"{i:05d}.jpg", "image/jpeg") if args.images == "original"
                       else (Path("data/processed/api_images_crop88") / f"{i:05d}.png", "image/png"))
        if not path.exists():
            raise SystemExit(f"{path} missing: run  python src/export_api_images.py --raw ~/Downloads --crop  first")
    else:
        path, media = png_for(i), "image/png"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


# ---------------------------------------------------------------------------
# 3. the prompts
# ---------------------------------------------------------------------------
LABELS = ", ".join(classes)
P1 = "Classify the object in this image. Answer with a single short label."
P2 = f"""This image shows one military ground vehicle. Classify it as exactly one of these
10 vehicle types:

{LABELS}

Answer with only the label, exactly as written above, and nothing else."""
CONTEXT = f"""You are classifying synthetic aperture radar (SAR) images from the MSTAR data set.

About the images:
- Each image is an X-band SAR image, not a photograph. Brightness shows how strongly
  the radar signal bounced back: metal edges and corners appear as bright spots,
  flat ground looks grainy grey ("speckle").
- The radar looks at the scene from the bottom of the image, so each vehicle casts a
  dark radar shadow extending towards the top of the image.
- Resolution is about 0.3 m per pixel, with one vehicle in the centre of the image.
  The vehicle can face any direction.

The vehicle is exactly one of these 10 types:
- 2S1: tracked self-propelled howitzer with a large turret and long gun
- BMP2: tracked infantry fighting vehicle with a small turret
- BRDM2: small 4-wheeled armoured scout car
- BTR60: 8-wheeled armoured personnel carrier
- BTR70: 8-wheeled armoured personnel carrier (very similar to BTR60)
- D7: bulldozer with a wide front blade
- T62: main battle tank with turret and long gun
- T72: main battle tank with turret and long gun (similar to T62)
- ZIL131: 6-wheeled military truck with a cab and cargo bed
- ZSU234: tracked anti-aircraft vehicle with a large boxy turret
"""
ANSWER = """Look at the overall size and shape of the bright return, the shape of the shadow,
and any features such as a gun barrel, blade, wheels or cargo bed.
Answer in this exact JSON format and nothing else:
{"label": "<one of the 10 labels>", "confidence": <number between 0 and 1>}"""


def build_content(prompt, i):
    if prompt == "p1":
        return [image_block(i), {"type": "text", "text": P1}]
    if prompt == "p2":
        return [image_block(i), {"type": "text", "text": P2}]
    if prompt == "p3":
        return [{"type": "text", "text": CONTEXT}, image_block(i),
                {"type": "text", "text": "Classify the vehicle in this image.\n" + ANSWER}]
    if prompt == "p4":
        ex = json.load(open(args.fewshot_json))["train_images"]
        blocks = [{"type": "text", "text": CONTEXT + "\nHere is one labelled example image of each type:"}]
        for n in ex:
            j = name_to_i[n]
            blocks += [{"type": "text", "text": f"Example: {classes[y[j]]}"}, image_block(j)]
        blocks += [{"type": "text", "text": "Now classify the vehicle in this new image:"},
                   image_block(i), {"type": "text", "text": ANSWER}]
        return blocks
    raise ValueError(prompt)


# ---------------------------------------------------------------------------
# 4. turning an answer into one of our labels
# ---------------------------------------------------------------------------
def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


LABEL_KEYS = {norm(c): c for c in classes}
LABEL_KEYS.update({"zsu234": "ZSU234", "zsu23": "ZSU234", "brdm": "BRDM2"})


def parse(prompt, text):
    """Returns (label or None, confidence or None). None = invalid answer (counts as wrong)."""
    text = text.strip()
    if prompt in ("p3", "p4"):
        m = re.search(r"\{.*\}", text, re.S)
        try:
            obj = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            obj = None
        if not obj or "label" not in obj:
            return None, None
        lab = LABEL_KEYS.get(norm(str(obj["label"])))
        conf = obj.get("confidence")
        return lab, float(conf) if isinstance(conf, (int, float)) else None
    if prompt == "p2":
        return LABEL_KEYS.get(norm(text)), None
    # p1: free answer. Only counted as a label if it names exactly one of our types.
    found = {c for k, c in LABEL_KEYS.items() if k in norm(text)}
    return (found.pop() if len(found) == 1 else None), None


# ---------------------------------------------------------------------------
# 5. calling the API (answers are saved line by line, so runs can be resumed)
# ---------------------------------------------------------------------------
def run_prompt(prompt):
    out_file = OUT / f"api_responses_{args.images}_{prompt}.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(l)["index"] for l in open(out_file)}
    todo = [int(i) for i in sub_idx if int(i) not in done]
    print(f"{prompt}: {len(done)} already answered, {len(todo)} to go")
    if not todo:
        return
    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
    with open(out_file, "a") as f:
        for n, i in enumerate(todo, 1):
            for attempt in range(5):
                try:
                    t0 = time.time()
                    r = client.messages.create(model=args.model, max_tokens=100, temperature=0,
                                               messages=[{"role": "user", "content": build_content(prompt, i)}])
                    break
                except (anthropic.RateLimitError, anthropic.APIConnectionError,
                        anthropic.InternalServerError) as e:
                    wait = 2 ** attempt * 5
                    print(f"  {type(e).__name__}, retry in {wait}s")
                    time.sleep(wait)
            else:
                raise SystemExit("API keeps failing; stopped. Run again later to continue.")
            text = "".join(b.text for b in r.content if b.type == "text")
            f.write(json.dumps({"index": i, "name": str(names[i]), "true": classes[y[i]],
                                "answer": text, "model": r.model,
                                "input_tokens": r.usage.input_tokens,
                                "output_tokens": r.usage.output_tokens,
                                "seconds": round(time.time() - t0, 2)}) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(todo)}")


# ---------------------------------------------------------------------------
# 6. scoring: same metrics for the API answers and for our CNNs
# ---------------------------------------------------------------------------
def metrics(true, pred):
    k = len(classes)
    cm = np.zeros((k, k), int)
    valid = [p is not None for p in pred]
    for t, p in zip(true, pred):
        if p is not None:
            cm[classes.index(t), classes.index(p)] += 1
    n = len(true)
    correct = sum(t == p for t, p in zip(true, pred))
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    rec = np.diag(cm) / np.array([max(sum(t == c for t in true), 1) for c in classes])
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"n": n, "accuracy": correct / n, "macro_f1": float(f1.mean()),
            "invalid_answers": n - sum(valid),
            "per_class_recall": dict(zip(classes, rec.round(3).tolist())),
            "confusion_matrix": cm.tolist()}


def score_api(prompt):
    f = OUT / f"api_responses_{args.images}_{prompt}.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in open(f)]
    keep = set(int(i) for i in sub_idx)
    rows = [r for r in rows if r["index"] in keep]
    pred = [parse(prompt, r["answer"])[0] for r in rows]
    res = metrics([r["true"] for r in rows], pred)
    tin = sum(r["input_tokens"] for r in rows); tout = sum(r["output_tokens"] for r in rows)
    res.update({"model": rows[0]["model"] if rows else None,
                "input_tokens": tin, "output_tokens": tout,
                "cost_usd": round(tin / 1e6 * args.price_in + tout / 1e6 * args.price_out, 4),
                "cost_per_image_usd": round((tin / 1e6 * args.price_in + tout / 1e6 * args.price_out)
                                            / max(len(rows), 1), 5),
                "seconds_per_image": round(float(np.mean([r["seconds"] for r in rows])), 2) if rows else None,
                "example_answers": [r["answer"] for r in rows[:5]]})
    return res


def score_cnn(path):
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)
    norm_file = Path(str(path).replace(".keras", "_norm.json"))
    if norm_file.exists():                      # few-shot models: own normalisation
        nm = json.load(open(norm_file)); mean, std = nm["mean"], nm["std"]
    else:                                       # full models: training-split statistics
        tr = X[split == "train"]; mean, std = float(tr.mean()), float(tr.std())
    x = ((X[sub_idx][:, LO:LO + CROP, LO:LO + CROP] - mean) / std)[..., None].astype(np.float32)
    t0 = time.time()
    p = model.predict(x, batch_size=200, verbose=0).argmax(1)
    res = metrics([classes[i] for i in y[sub_idx]], [classes[i] for i in p])
    res.update({"cost_usd": 0.0, "seconds_per_image": round((time.time() - t0) / len(sub_idx), 4)})
    return res


# ---------------------------------------------------------------------------
if args.dry_run:
    for i in sub_idx:
        png_for(int(i))
    ex = json.load(open(args.fewshot_json))["train_images"] if Path(args.fewshot_json).exists() else []
    for n in ex:
        png_for(name_to_i[n])
    print(f"{len(sub_idx)} test images (+{len(ex)} one-shot examples) written to {IMG_DIR}/")
    print("\n--- p1 ---\n" + P1 + "\n\n--- p2 ---\n" + P2 + "\n\n--- p3 ---\n" + CONTEXT + "\n" + ANSWER)
    print("\n--- p4 --- = p3 + one labelled example image per type"
          + ("" if ex else f" (needs {args.fewshot_json}: run train_fewshot.py first)"))
    raise SystemExit

if not args.score_only:
    for p in args.prompts:
        run_prompt(p)

summary = {"subset": str(subset_file), "n_images": int(len(sub_idx)), "api_model": args.model,
           "prices_usd_per_mtok": {"input": args.price_in, "output": args.price_out}, "results": {}}
for p in ["p1", "p2", "p3", "p4"]:
    r = score_api(p)
    if r:
        summary["results"][f"claude_{p}"] = r
for m in args.cnn:
    summary["results"][Path(m).stem] = score_cnn(m)
summary["images"] = args.images
json.dump(summary, open(OUT / f"api_comparison_{args.images}.json", "w"), indent=2)
print(f"\n{'method':32s} {'accuracy':>9s} {'macro F1':>9s} {'invalid':>8s} {'USD/img':>9s} {'s/img':>7s}")
for k, r in summary["results"].items():
    print(f"{k:32s} {r['accuracy']:9.3f} {r['macro_f1']:9.3f} {r['invalid_answers']:8d} "
          f"{r.get('cost_per_image_usd', 0):9.4f} {r['seconds_per_image']:7.3f}")
print(f"(chance = {1 / len(classes):.3f}) | saved {OUT / f'api_comparison_{args.images}.json'}")
