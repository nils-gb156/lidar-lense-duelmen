"""CLIP image embeddings of all DOP patches: SkyCLIP (continual pretraining on SkyScript, OSM-labelled aerial images).

Weights: SkyScript S3 bucket, zip with one epoch_20.pt (downloaded and unpacked to
data/cache/weights/skyclip/ on the first run, the zip is deleted afterwards).
Variant (--variant):
    vitl14_top30pct   ViT-L-14, 768 dim, 4.3 GB download

The checkpoint contains the full training state (5.1 GB unpacked), which needs that much
free RAM while loading. The model uses QuickGELU, as in the SkyScript notebooks.

Output: data/embeddings/dop_image_embeddings_skyclip_<variant>.npz (+ .meta.json)
See embed_common.py for input, output and resume behaviour.

Usage:
    python pipeline/04_embed/embed_skyclip.py --limit 256     # quick test, writes *_test files
    python pipeline/04_embed/embed_skyclip.py
"""

from embed_common import run

if __name__ == "__main__":
    run("skyclip", "vitl14_top30pct", __doc__)
