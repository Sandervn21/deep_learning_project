"""Week 3, part 2: compare our CNNs with Claude, via the UvA AI chat (aichat.uva.nl).

The requests are sent to the UvA chat in exactly the same format as the website itself
uses when you attach an image: the image goes INSIDE the chat message (a "file" part,
data URL), so the model sees the pixels. (The UvA-AI-proxy uploads images as documents
instead; then the model only gets a text description - not usable here.)
Login: the session cookie that the proxy's start.sh saved (.session_token). The proxy
server itself does not need to run.

The same 200 test images (20 per vehicle type) are classified by:
  - Claude, with 4 prompts that give more and more information
      p1  minimal: "classify the object" (free answer)
      p2  the 10 possible labels
      p3  labels + explanation of radar images and of each vehicle (JSON answer)
      p4  as p3 + ONE labelled example image per vehicle type (one-shot).
          The examples are the 10 images the K=1 few-shot CNN was trained on. The UvA chat
          allows max 10 images per message, so they are sent as one reference sheet.
  - our CNNs, on exactly the same images (see --cnn)

Steps, from the project folder:
    python src/api_compare.py --make-images        # choose the 200 images, save PNGs (once)
    python src/api_compare.py --test               # check login + that the image arrives
    python src/api_compare.py --limit 10           # small pilot
    caffeinate -i python src/api_compare.py        # all 4 prompts, 200 images
    python src/api_compare.py --score-only --cnn models/aconvnet_afrl.keras \
        models/aconvnet_fewshot_k1_s0.keras        # scores only, no new requests

Images: exactly the array the CNN gets (centre 88x88 of the 128x128 chip, raw magnitude),
saved with PIL as 8-bit PNG: 0 -> black, UPPER -> white (brighter pixels clipped), with
UPPER = the 99th percentile of all training pixels (one fixed value for all images).
No log scale, no per-image contrast, no enlarging. PNGs go to data/processed/api_images/.

Output (results/):
    api_comparison.json   "setup": the 200 images and how the PNGs were made;
                          "results": scores of Claude (p1-p4) and our CNNs
    api_responses.jsonl   every raw answer of Claude (one line per image and prompt).
                          Saved as they come in, so a run that stops halfway can simply
                          be started again: answers already there are skipped.
Every request is a new chat, so the chats also appear in your UvA chat history.

Notes for the report: no temperature setting is possible via the UvA chat, so answers
are not fixed; and there is no cost per image (the UvA pays).

Requires numpy and pillow (and tensorflow for --cnn). The HTTP part uses the standard library.
"""
import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/processed/mstar_afrl.npz")
ap.add_argument("--session-file", default="~/Programming/UvA-AI-proxy/.session_token",
                help="cookie file written by the UvA-AI-proxy's start.sh")
ap.add_argument("--model", default="claude-sonnet-5.5", help="UvA model id (as the website sends it)")
ap.add_argument("--prompts", nargs="+", default=["p1", "p2", "p3", "p4"])
ap.add_argument("--limit", type=int, default=None, help="only the first N images (pilot)")
ap.add_argument("--cnn", nargs="*", default=[], help="Keras models to score on the same images")
ap.add_argument("--make-images", action="store_true", help="choose the 200 images and save the PNGs")
ap.add_argument("--test", action="store_true", help="send one image and ask for a description")
ap.add_argument("--score-only", action="store_true")
ap.add_argument("--dry-run", action="store_true", help="show the prompts, send nothing")
args = ap.parse_args()

CROP, LO = 88, 20
IMG_DIR = Path("data/processed/api_images")
OUT = Path("results"); OUT.mkdir(exist_ok=True)
COMPARISON = OUT / "api_comparison.json"
RESPONSES = OUT / "api_responses.jsonl"
d = np.load(args.data)
X, y, split, names = d["X"], d["y"], d["split"], d["names"]
classes = [str(c) for c in d["classes"]]
name_to_i = {str(n): i for i, n in enumerate(names)}
# one-shot examples = the 10 training images of the K=1, seed-0 few-shot CNN
fewshot = json.load(open(OUT / "fewshot_summary.json"))
examples = [name_to_i[n] for n in fewshot["runs"]["k1_s0"]["train_images"]]
comparison = json.load(open(COMPARISON)) if COMPARISON.exists() else {}


def make_images():
    """Choose the fixed subset (20 random test images per class, seed 0) and save PNGs."""
    from PIL import Image
    setup = comparison.get("setup")
    if setup is None:
        rng = np.random.default_rng(0)
        te = np.where(split == "test")[0]
        idx = np.concatenate([np.sort(rng.choice(te[y[te] == c], 20, replace=False))
                              for c in range(len(classes))])
        idx = idx[rng.permutation(len(idx))]
        upper = float(np.percentile(X[split == "train"][:, LO:LO + CROP, LO:LO + CROP], 99))
        setup = {"indices": idx.tolist(), "names": names[idx].tolist(),
                 "labels": [classes[i] for i in y[idx]], "per_class": 20, "seed": 0,
                 "image_upper_limit": upper,
                 "image_rule": "pixel = clip(magnitude / upper_limit, 0, 1) * 255; "
                               "upper_limit = 99th percentile of training pixels (centre 88x88)",
                 "image_format": "PNG, 8-bit grey, 88x88"}
        comparison["setup"] = setup
        json.dump(comparison, open(COMPARISON, "w"), indent=2)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for i in setup["indices"] + examples:
        a = np.clip(X[i][LO:LO + CROP, LO:LO + CROP] / setup["image_upper_limit"], 0, 1) * 255
        Image.fromarray(a.round().astype(np.uint8), mode="L").save(IMG_DIR / f"{i:05d}.png")
    print(f"{len(setup['indices'])} test images + {len(examples)} examples saved in {IMG_DIR}/")


if args.make_images:
    make_images()
    raise SystemExit
if "setup" not in comparison:
    raise SystemExit("No image subset yet: run  python src/api_compare.py --make-images  first")
sub_idx = comparison["setup"]["indices"]
if args.limit:
    sub_idx = sub_idx[:args.limit]


def image_part(i):
    path = IMG_DIR / f"{i:05d}.png"
    if not path.exists():
        raise SystemExit(f"{path} missing: run  python src/api_compare.py --make-images  first")
    b64 = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "file", "url": f"data:image/png;base64,{b64}",
            "mediaType": "image/png", "filename": f"{i:05d}.png"}


def example_sheet():
    """One PNG with the 10 one-shot examples in a 5 x 2 grid, label above each (made once)."""
    path = IMG_DIR / "oneshot_examples_sheet.png"
    if not path.exists():
        from PIL import Image, ImageDraw
        W, H, BAND, GAP = 88, 88, 16, 6
        sheet = Image.new("L", (5 * (W + GAP) + GAP, 2 * (H + BAND + GAP) + GAP), 255)
        draw = ImageDraw.Draw(sheet)
        for k, j in enumerate(examples):
            x, yy = GAP + (k % 5) * (W + GAP), GAP + (k // 5) * (H + BAND + GAP)
            draw.text((x + 2, yy + 2), classes[y[j]], fill=0)
            sheet.paste(Image.open(IMG_DIR / f"{j:05d}.png"), (x, yy + BAND))
        sheet.save(path)
    b64 = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "file", "url": f"data:image/png;base64,{b64}",
            "mediaType": "image/png", "filename": "reference_sheet.png"}


def text(t):
    return {"type": "text", "text": t}


# ---------------------------------------------------------------------------
# the prompts
# ---------------------------------------------------------------------------
LABELS = ", ".join(classes)
P1 = "Classify the object in this image. Answer with a single short label."
P2 = f"""This image shows one military ground vehicle. Classify it as exactly one of these
10 vehicle types:

{LABELS}

Answer with only the label, exactly as written above, and nothing else."""
CONTEXT = """You are classifying synthetic aperture radar (SAR) images from the MSTAR data set.

About the images:
- Each image is an X-band SAR image, not a photograph. Brightness shows how strongly
  the radar signal bounced back: metal edges and corners appear as bright spots,
  flat ground looks grainy grey or dark ("speckle").
- The radar looks at the scene from the bottom of the image, so each vehicle casts a
  dark radar shadow extending towards the top of the image.
- Resolution is about 0.3 m per pixel; the image (88 x 88 pixels) shows an area of
  roughly 27 x 27 m with one vehicle in the centre. The vehicle can face any direction.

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
        return [image_part(i), text(P1)]
    if prompt == "p2":
        return [image_part(i), text(P2)]
    if prompt == "p3":
        return [text(CONTEXT), image_part(i), text("Classify the vehicle in this image.\n" + ANSWER)]
    if prompt == "p4":
        # The UvA chat accepts at most 10 images per message, so the 10 labelled examples
        # go in ONE reference image (pixels unchanged, label above each example).
        return [text(CONTEXT + "\nThe first image is a reference sheet with one labelled example "
                     "image of each of the 10 types (the label is written above each example)."),
                example_sheet(),
                text("Now classify the vehicle in this new image:"), image_part(i), text(ANSWER)]
    raise ValueError(prompt)


# ---------------------------------------------------------------------------
# turning an answer into one of our labels (None = invalid, counts as wrong)
# ---------------------------------------------------------------------------
def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


LABEL_KEYS = {norm(c): c for c in classes}
LABEL_KEYS.update({"zsu23": "ZSU234", "brdm": "BRDM2"})


def parse(prompt, answer):
    # the UvA chat adds source markers such as "[0]" to answers: remove them first
    answer = re.sub(r"\[\d+\]", "", answer).strip()
    if prompt in ("p3", "p4"):
        m = re.search(r"\{.*\}", answer, re.S)
        try:
            obj = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            obj = None
        if not obj or "label" not in obj:
            return None
        return LABEL_KEYS.get(norm(str(obj["label"])))
    if prompt == "p2":
        return LABEL_KEYS.get(norm(answer))
    found = {c for k, c in LABEL_KEYS.items() if k in norm(answer)}   # p1: free answer
    return found.pop() if len(found) == 1 else None


# ---------------------------------------------------------------------------
# sending (one new request per image; answers saved line by line)
# ---------------------------------------------------------------------------
class UvAError(Exception):
    pass


def ask_uva(cookie, parts):
    """One new chat on aichat.uva.nl with these message parts; returns (answer, model)."""
    import random, string, urllib.request, urllib.error
    from datetime import datetime, timezone
    rid = lambda n: "".join(random.choices(string.ascii_letters + string.digits, k=n))
    payload = {"id": rid(36),
               "message": {"parts": parts, "id": rid(16), "role": "user"},
               "flags": {"studyMode": False, "enforceInternetSearch": False,
                         "enforceArtifactCreation": False, "enforceImageGeneration": False,
                         "regenerate": False, "continue": False, "isNewChat": True},
               "overrides": {"model": args.model},
               "requestTime": datetime.now(timezone.utc).isoformat(), "parentMessageId": None}
    base = os.environ.get("UVA_BASE_URL", "https://aichat.uva.nl")
    req = urllib.request.Request(f"{base}/api/v1/chat",
                                 data=json.dumps(payload).encode(), method="POST",
                                 headers={"Cookie": cookie, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            body = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit("UvA login expired: run  bash ./start.sh  in the UvA-AI-proxy folder "
                             "again (log in, then stop it with Control+C) and start this again.")
        raise UvAError(f"HTTP {e.code}: {e.read()[:300]!r}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise UvAError(str(e))
    text, model = [], None
    for line in body.split("\n"):              # server-sent events, as in the proxy
        if not line.startswith("data: "):
            continue
        try:
            ev = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text-delta":
            text.append(ev.get("delta", ""))
        elif ev.get("type") == "finish":
            model = (ev.get("messageMetadata") or {}).get("model")
        elif ev.get("type") == "error":
            raise UvAError(str(ev)[:300])
    return "".join(text), model


def read_responses(prompt):
    if not RESPONSES.exists():
        return []
    return [r for r in map(json.loads, open(RESPONSES)) if r["prompt"] == prompt]


def run_prompt(cookie, prompt):
    done = {r["index"] for r in read_responses(prompt)}
    todo = [i for i in sub_idx if i not in done]
    print(f"{prompt}: {len(done)} already answered, {len(todo)} to go")
    with open(RESPONSES, "a") as f:
        for n, i in enumerate(todo, 1):
            for attempt in range(5):
                try:
                    t0 = time.time()
                    answer, model = ask_uva(cookie, build_content(prompt, i))
                    break
                except UvAError as e:
                    wait = 2 ** attempt * 5
                    print(f"  error ({e}), retry in {wait}s")
                    time.sleep(wait)
            else:
                raise SystemExit("UvA keeps failing; stopped. Run again later to continue.")
            f.write(json.dumps({"prompt": prompt, "index": i, "name": str(names[i]),
                                "true": classes[y[i]],
                                "answer": answer, "model": model or args.model,
                                "seconds": round(time.time() - t0, 2)}) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(todo)}")


# ---------------------------------------------------------------------------
# scoring: the same metrics for Claude and for our CNNs
# ---------------------------------------------------------------------------
def metrics(true, pred):
    k = len(classes)
    cm = np.zeros((k, k), int)
    for t, p in zip(true, pred):
        if p is not None:
            cm[classes.index(t), classes.index(p)] += 1
    n_true = np.array([sum(t == c for t in true) for c in classes])
    rec = np.diag(cm) / np.maximum(n_true, 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"n": len(true), "accuracy": sum(t == p for t, p in zip(true, pred)) / len(true),
            "macro_f1": float(f1.mean()), "invalid_answers": sum(p is None for p in pred),
            "per_class_recall": dict(zip(classes, rec.round(3).tolist())),
            "confusion_matrix": cm.tolist()}


def score_api(prompt):
    keep = set(sub_idx)
    rows = [r for r in read_responses(prompt) if r["index"] in keep]
    if not rows:
        return None
    res = metrics([r["true"] for r in rows], [parse(prompt, r["answer"]) for r in rows])
    res.update({"model": rows[0]["model"] if rows else None,
                "seconds_per_image": round(float(np.mean([r["seconds"] for r in rows])), 2),
                "example_answers": [r["answer"] for r in rows[:5]]})
    return res


def score_cnn(path):
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)
    norm_file = Path(str(path).replace(".keras", "_norm.json"))
    if norm_file.exists():                      # few-shot models: their own normalisation
        nm = json.load(open(norm_file)); mean, std = nm["mean"], nm["std"]
    else:                                       # full models: training-split statistics
        tr = X[split == "train"]; mean, std = float(tr.mean()), float(tr.std())
    x = ((X[sub_idx][:, LO:LO + CROP, LO:LO + CROP] - mean) / std)[..., None].astype(np.float32)
    t0 = time.time()
    p = model.predict(x, batch_size=200, verbose=0).argmax(1)
    res = metrics([classes[i] for i in y[sub_idx]], [classes[i] for i in p])
    res["seconds_per_image"] = round((time.time() - t0) / len(sub_idx), 4)
    return res


# ---------------------------------------------------------------------------
def load_cookie():
    sf = Path(args.session_file).expanduser()
    if not sf.exists():
        raise SystemExit(f"{sf} not found: run  bash ./start.sh  in the UvA-AI-proxy folder once "
                         "(log in), or give the right path with --session-file")
    return sf.read_text().strip()


if args.test:
    # Good: a small, grainy black/grey image with a bright shape and a dark area above it.
    # Bad: "NO IMAGE", or talk about documents.
    t0 = time.time()
    answer, model = ask_uva(load_cookie(), [
        image_part(sub_idx[0]),
        text("Describe this image in two sentences: size, colours and the main shapes you see. "
             "If you cannot see any image, say exactly: NO IMAGE.")])
    print(f"Model: {model}   ({time.time() - t0:.1f} s)\nAnswer: {answer}")
    raise SystemExit

if args.dry_run:
    for p, t in [("p1", P1), ("p2", P2), ("p3", CONTEXT + "\n" + ANSWER)]:
        print(f"--- {p} ---\n{t}\n")
    print("--- p4 --- = p3 + one reference sheet with a labelled example per type")
    raise SystemExit

if not args.score_only:
    cookie = load_cookie()
    for p in args.prompts:
        run_prompt(cookie, p)

summary = {"setup": comparison["setup"], "n_images": len(sub_idx), "api_model": args.model,
           "via": "aichat.uva.nl, image inside the message (as the website sends it)",
           "note": "no temperature setting possible", "results": {}}
for p in ["p1", "p2", "p3", "p4"]:
    r = score_api(p)
    if r:
        summary["results"][f"claude_{p}"] = r
for m in args.cnn:
    summary["results"][Path(m).stem] = score_cnn(m)
json.dump(summary, open(COMPARISON, "w"), indent=2)
print(f"\n{'method':30s} {'accuracy':>9s} {'macro F1':>9s} {'invalid':>8s} {'s/img':>7s}")
for k, r in summary["results"].items():
    print(f"{k:30s} {r['accuracy']:9.3f} {r['macro_f1']:9.3f} {r['invalid_answers']:8d} "
          f"{r['seconds_per_image']:7.3f}")
print(f"(chance = 0.100) | saved {COMPARISON}")
