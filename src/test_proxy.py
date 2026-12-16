"""Quick check that the UvA AI proxy works and that images get through.

Start the proxy first (bash ./start.sh in the UvA-AI-proxy folder), then from the
project folder:
    python src/test_proxy.py                 # lists the models, tests with "sonnet"
    python src/test_proxy.py --model <name>  # test a specific model from the list

It sends ONE image (a test image from data/processed/api_images/) and asks the model
to describe it. If the answer describes a grainy grey/black image with a bright shape,
the image arrived. If it says it cannot see an image, images do not get through.
"""
import argparse
import base64
import time
from pathlib import Path

from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", default="http://localhost:8000/v1")
ap.add_argument("--model", default="claude-sonnet-4.6")
args = ap.parse_args()

client = OpenAI(base_url=args.base_url, api_key="uva")
print("Models offered by the proxy:")
for m in client.models.list().data:
    print("  ", m.id)

img = sorted(Path("data/processed/api_images").glob("*.png"))
if not img:
    raise SystemExit("No images yet: run  python src/make_api_images.py  first")
b64 = base64.standard_b64encode(img[0].read_bytes()).decode()
t0 = time.time()
r = client.chat.completions.create(model=args.model, messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
    {"type": "text", "text": "Describe this image in two sentences: size, colours and the main "
                             "shapes you see. If you cannot see any image, say exactly: NO IMAGE."}]}])
print(f"\nModel: {getattr(r, 'model', args.model)}   ({time.time() - t0:.1f} s)")
print("Answer:", r.choices[0].message.content)
