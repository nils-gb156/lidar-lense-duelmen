# Literature notes – LiDAR Lens Dülmen

PDFs are kept locally in `docs/literature/` (ignored by git, never committed). One section per source: core idea, what the project uses, key facts with page/figure.

## Radford et al. (2021) – CLIP
Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. arXiv:2103.00020.

- **Core idea:** an image encoder and a text encoder are trained jointly on 400 million (image, text) pairs from the internet. In each batch the matching pairs (diagonal of the N × N similarity matrix) must be more similar than all other pairs (contrastive pre-training, Fig. 1).
- **Zero-shot:** class names are written into a prompt ("A photo of a {object}."), encoded by the text encoder; the closest text wins (Fig. 1, parts 2 and 3).
- **Used in the project:** frozen CLIP image encoder as teacher for the DOP crops, CLIP text encoder for search queries. The weights used are not the original OpenAI weights but GeoRSCLIP ViT-H/14, loaded via open_clip.
- **Figure for slides:** Fig. 1 (p. 2).

## Hess et al. (2023) – LidarCLIP
Hess, G., Tonderski, A., Petersson, C., Åström, K., & Svensson, L. (2023). LidarCLIP or: How I learned to talk to point clouds. arXiv:2212.06858.

- **Core idea:** there are no text–lidar datasets, but millions of image–lidar pairs. A lidar encoder is trained to reproduce the embedding of a frozen CLIP image encoder for the matching image; images act as intermediary between text and point clouds (Sec. 3, Fig. 2).
- **Loss:** MSE or cosine similarity on matching pairs only (Eq. 3, 4). Advantage over contrastive loss: no large batch sizes needed; the goal is to map into an existing space, not to learn a new one (Sec. 3). MSE gives clearly better retrieval than cosine: P@10 0.869 vs. 0.781, P@100 0.810 vs. 0.748 (Tab. 4).
- **Setup:** automotive dataset ONCE, about 1 million scenes, about 7 million image–lidar pairs; CLIP ViT-L/14 (d = 768); lidar encoder SST (Sec. 4). Point clouds are cropped to the camera field of view.
- **Results:** lidar-based retrieval is generally on par with image-based retrieval, with complementary strengths (abstract).
- **Joint retrieval (most relevant for the project):** every tested way of combining image and lidar beats both single modalities (Tab. 5, ONCE val, mean over all prompts):
  - image only P@10 0.856 / P@100 0.810; lidar only 0.813 / 0.803
  - mean feature (average of image and lidar vectors, best) 0.944 / 0.876; mean score 0.919 / 0.874; mean ranking 0.888 / 0.854; re-ranking 0.875–0.925
- Per category: objects (Tab. 2) P@10 image 0.84, lidar 0.92, joint 0.96 (lidar alone best for bus and cyclist); scene conditions (Tab. 3) image 0.95, lidar 0.67, joint 0.97.
- Domain transfer to nuScenes (Tab. 6): lidar-only retrieval drops, the joint method stays robust and beats camera-only.
- **Noise:** preprocessing errors and visibility differences between sensors are mitigated by the large number of training pairs (Sec. 3) – the project has far fewer pairs (≈ 74 k in Dülmen), hence pair filtering and Münster as additional training area.
- **Evaluation method (Sec. 4, 4.2, App. D; read 2026-11-29 from arxiv.org/html/2212.06858):** "lack of direct ground truth for the task" (Sec. 4). Retrieval is evaluated on held-out ONCE val/test (database size not stated) with ground truth from existing labels, not by manual inspection: object queries (car, truck, bus, pedestrian, cyclist, plus "nearby" < 15 m) count a scene as positive "if it contains one or more instances of that object" (ONCE boxes); scene queries (night, day, sunny, rainy, busy, empty) use ONCE metadata (time of day, weather; exact mapping not stated). Prompts: average of many text embeddings, for objects the 85 ViLD templates. Metric only P@10 and P@100; recall@K not used because "it is hard to interpret when the number of positives is in the thousands". Image, lidar and joint compared in the same tables (same database implied, not stated). Additionally zero-shot classification (Tab. 1), domain transfer to nuScenes (Tab. 6: lidar-only drops to P@10 0.46, joint 0.74, image 0.69), generation (FID); qualitative figures only for colour/lighting and multi-prompt queries.
- **Used in the project:** the training concept (teacher–student distillation, MSE loss), joint retrieval (mean of DOP and LiDAR vector) as variant "combination" and basis of the research question. The published weights do not fit (automotive data, different CLIP model).
- **Figure for slides:** Fig. 2 (p. 3).

## Xue et al. (2023) – ULIP
Xue, L., Gao, M., Xing, C., Martín-Martín, R., Wu, J., Xiong, C., Xu, R., Niebles, J. C., & Savarese, S. (2023). ULIP: Learning a unified representation of language, images, and point clouds for 3D understanding. arXiv:2212.05171.

- **Core idea:** a 3D encoder is aligned with the pre-aligned image–text space of a frozen vision-language model, using automatically synthesised triplets (text, rendered image, point cloud) of CAD models (Fig. 1, Sec. 3).
- **Data:** ShapeNet55, about 52.5 k 3D objects with 55 categories; text from the category metadata with prompt templates.
- **Training:** contrastive loss between 3D and image / text features; CLIP frozen.
- **Backbone-agnostic:** PointNet++, PointMLP, PointBERT; improves 3D classification and zero-shot classification (ModelNet40, ScanObjectNN).
- **Used in the project:** candidate for pretrained encoder weights (ULIP / ULIP-2) as starting point. Limits: single objects instead of aerial scenes (domain gap), aligned to a different CLIP model than the project's teacher, old software stack.
- **Figure for slides:** Fig. 1 (p. 1).

## Yu et al. (2022) – Point-BERT
Yu, X., Tang, L., Rao, Y., Huang, T., Zhou, J., & Lu, J. (2022). Point-BERT: Pre-training 3D point cloud transformers with masked point modeling. arXiv:2111.14819.

- **Core idea:** BERT-style self-supervised pre-training for a standard Transformer on point clouds. The cloud is split into local patches (centres by farthest point sampling, neighbours by kNN), a mini-PointNet embeds each patch, and the Transformer learns to predict the discrete tokens of masked patches (Masked Point Modeling, Sec. 3).
- **Tokenizer:** a dVAE with a DGCNN, vocabulary size 8192, learned before the pre-training (Sec. 3.1, 4.1). An auxiliary contrastive task (MoCo) adds high-level semantics (Sec. 3.3).
- **Setup:** pre-training on ShapeNet; 1,024 points per object in 64 patches of 32 points; Transformer depth 12, width 384, 6 heads; 25–45 % of patches masked (Sec. 4.1). The input is xyz only (Sec. 3.1).
- **Results:** ModelNet40 93.8 % (8k points, Tab. 1); ScanObjectNN PB-T50-RS 83.07 % (Tab. 4).
- **Used in the project:** the architecture family of the encoder. The project does not use the Point-BERT weights but the OpenShape weights, whose PointBERT is scaled up (see below).
- **Figure for slides:** Fig. 3 (p. 4).

## Liu et al. (2023) – OpenShape
Liu, M., Shi, R., Kuang, K., Zhu, Y., Li, X., Han, S., Cai, H., Porikli, F., & Su, H. (2023). OpenShape: Scaling up 3D shape representation towards open-world understanding. arXiv:2305.10764.

- **Core idea:** a 3D encoder is aligned with the frozen CLIP text and image spaces by contrastive learning on (point cloud, text, image) triplets (Eq. 1, Fig. 2).
- **Data:** 876 k shapes from Objaverse, ShapeNetCore, 3D-FUTURE and ABO; texts filtered and enriched; 10,000 points per shape, sampled from the mesh surface with colours from the textures (Sec. 3.2, 3.3).
- **CLIP model:** mostly OpenCLIP ViT-bigG/14 (Sec. 3.1).
- **Backbone:** PointBERT and SparseConv scale best (Sec. 3.4). The 32.3 M PointBERT has 12 layers, width 512, 8 heads, 384 patches (App., Tab. 4).
- **Results (PointBERT):** zero-shot top-1 46.8 % on Objaverse-LVIS, 84.4 % on ModelNet40 (Tab. 2).
- **Colour:** ablation "xyz only" vs. full: Objaverse-LVIS 39.6 vs. 42.0, ModelNet40 83.6 vs. 83.1 (Tab. 3; scaled SparseConv, not PointBERT).
- **Limits named by the authors:** mainly synthetic training data, sim-to-real gap (Sec. 5).
- **Used in the project:** pretrained backbone `openshape-pointbert-vitg14-rgb`, fine-tuned with a new 1024-dim head (see `docs/encoder_comparison.md`). The constant RGB = 0.4 for missing colour is not from the paper but from the README of the loader (https://huggingface.co/OpenShape/openshape-demo-support, accessed 2026-12-04).
- **Figure for slides:** Fig. 2 (p. 4).

## Data documentation
- Bezirksregierung Köln (2020). Nutzerinformationen für die 3D-Messdaten aus dem Laserscanning für NRW. Stand 02/2020. – Point classes (1, 2, 9, 17, 18, 20, 21, 24, 26); class 20 = last return not ground, used for building models; no dedicated building class.
- Geobasis NRW. 3D-Messdaten NW; Digitale Orthophotos NW (current and historical, DOP10 since 2014 with 10 cm GSD). OpenGeodata NRW, dl-de/zero-2.0.

## Models used, papers not read yet
Weights used for the DOP embeddings; the corresponding papers have not been read and summarised yet:
- GeoRSCLIP, RS5M dataset (weights: Hugging Face `Zilun/GeoRSCLIP`)
- SkyCLIP, SkyScript dataset (weights: SkyScript release, `SkyCLIP_ViT_L14_top30pct`)
