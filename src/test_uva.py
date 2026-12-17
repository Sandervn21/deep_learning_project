"""Quick check: does the UvA chat login work, and does the model really see the image?

Sends ONE test image (data/processed/api_images/03665.png) to aichat.uva.nl in the same
format as the website, and asks the model to describe it.
    python src/test_uva.py
    python src/test_uva.py --model claude-sonnet-5.5 --session-file <path to .session_token>

Good: the answer describes a small, grainy black/grey image with a bright white shape
in the middle and a dark area above it. Bad: "NO IMAGE", or talk about documents.
"""
import argparse
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--session-file", default="~/Programming/UvA-AI-proxy/.session_token")
ap.add_argument("--model", default="claude-sonnet-5.5")
a = ap.parse_args()

# reuse the request code of api_compare.py
sys.argv = [sys.argv[0], "--dry-run", "--model", a.model]
src = Path(__file__).with_name("api_compare.py").read_text()
src = src.split("# ---------------------------------------------------------------------------\nif args.dry_run")[0]
exec(compile(src, "api_compare.py", "exec"))

sf = Path(a.session_file).expanduser()
if not sf.exists():
    raise SystemExit(f"{sf} not found: run  bash ./start.sh  in the UvA-AI-proxy folder (log in) first")
t0 = time.time()
answer, model = ask_uva(sf.read_text().strip(), [
    image_part(3665),
    text("Describe this image in two sentences: size, colours and the main shapes you see. "
         "If you cannot see any image, say exactly: NO IMAGE.")])
print(f"Model: {model}   ({time.time() - t0:.1f} s)")
print("Answer:", answer)
