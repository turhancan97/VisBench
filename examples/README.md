# Example scripts

Each script in this directory is a runnable tour of one probe or one part of the
workflow. Run them from the repository root (`python examples/classify.py --data
/path/to/dataset`). All paths in the **Data it needs** column are relative to
`--data`; scripts with "no `--data`" either generate their own data or take a
saved probe.

The **Probe** column is the name passed to `visbench.get_probe(...)` (or the
task class when a script constructs a probe directly). **Extras** lists optional
dependencies beyond a core install; install them with e.g.
`pip install "visbench[hub]"`.

| Script | What it shows | Probe | Data it needs | Extras |
|---|---|---|---|---|
| [classify.py](classify.py) | Linear-probe object classification on cached features; first run extracts, later runs read the cache. | `classification` | `<data>/train/<class>/<image>` and `<data>/val/<class>/<image>` | — |
| [corners.py](corners.py) | Corner detection with a target computed from the images (Shi-Tomasi cornerness, `log1p`-compressed); no target folder or download. | `corner` | `<data>/train/images/*.jpg` and `<data>/val/images/*.jpg` (any photographs) | — |
| [correspond.py](correspond.py) | Zero-shot geometric correspondence: each image is warped by a known random homography, so matches need no annotations. | `correspondence` | `<data>` containing images, optionally a `--split` subdirectory | — |
| [custom_backbone.py](custom_backbone.py) | Probe an arbitrary `nn.Module` via `CustomBackbone`; `--finetune` shows the cache key follows the weights, `--register` shows named subclasses. | `classification` (or any `--probe`) | No `--data`: synthesises the `visbench demo` shapes dataset (needs torchvision's ResNet-18, ~45 MB). With `--data`: `<data>/train/<class>/<image>` and `<data>/val/<class>/<image>` | `timm` only if the custom backbone comes from timm |
| [custom_dataset.py](custom_dataset.py) | Bridge a `torch.utils.data` dataset or a Hugging Face `datasets.Dataset`, and why `cache_identity` must be a real per-item token. | `classification` | None by default (`torchvision.FakeData`); `--hf cifar10` loads the named HF dataset | `datasets` (`visbench[datasets]`) for `--hf` |
| [depth.py](depth.py) | Monocular depth probing following probe3d's protocol, with `linear` and `dpt` heads. | `depth` | `<data>/{train,val}/images/<stem>.jpg` paired by stem with `depths/<stem>.npy` (metres) or 16-bit PNG/TIFF in mm (`--target-scale 1000`) | — |
| [detect.py](detect.py) | Anchor-free single-scale object detection over frozen features; VOC's `difficult` asymmetry between train and val. | `detection` | `--voc`: `<data>/VOCdevkit/VOC2012/{JPEGImages,Annotations}`; default: `<data>/{train,val}/{JPEGImages,Annotations}` paired by stem | — |
| [edges.py](edges.py) | Low-level edge detection on Taskonomy `edge_texture`, with building-disjoint splits. | `edge_texture` | Taskonomy root: `<data>/rgb/<building>/...`, `<data>/edge_texture/<building>/...`, `<data>/splits/<partition>_<split>.csv` | — |
| [fine_grained_classify.py](fine_grained_classify.py) | Linear-probe species recognition (CUB-200-2011), a separate probe and board from basic-level classification. | `fine_grained_classification` | `<data>/train/<species>/<image>` and `<data>/val/<species>/<image>` | — |
| [keypoints.py](keypoints.py) | 2D keypoint regression against Taskonomy's dense corner/blob response surface (not sparse coordinates). | `keypoints2d` | Taskonomy root: `<data>/rgb/...`, `<data>/keypoints2d/...`, `<data>/splits/<partition>_<split>.csv` | — |
| [normals.py](normals.py) | Surface normal probing following probe3d's protocol; accepts `.npy` or 8-bit RGB normals and L2-normalises them on load. | `normals` | `<data>/{train,val}/images/<stem>.jpg` paired by stem with `normals/<stem>.npy` or an 8-bit RGB image | — |
| [occlusion_edges.py](occlusion_edges.py) | Mid-level occlusion-edge detection (depth discontinuity) on Taskonomy `edge_occlusion`, paired with `edges.py`. | `edge_occlusion` | Taskonomy root: `<data>/rgb/...`, `<data>/edge_occlusion/...`, `<data>/mask_valid/...`, `<data>/splits/<partition>_<split>.csv` | — |
| [orientation.py](orientation.py) | Gradient orientation as a unit vector `(cos 2t, sin 2t)` weighted by coherence; target computed from the images, no target folder. | `orientation` | `<data>/train/images/*.jpg` and `<data>/val/images/*.jpg` | — |
| [pose.py](pose.py) | Relative camera pose regression (wxyz quaternion + translation) under probe3d's pairwise protocol, on NAVI multiview objects. | `RelativePoseTask` (constructed directly) | NAVI release: `<data>/<object_id>/multiview_00_<device>/annotations.json` and `images/*.jpg` | — |
| [push_probe.py](push_probe.py) | Push a trained probe to the Hugging Face Hub (dry run unless `--push`; private by default) or pull one back with `--pull`. | `classification` (the saved probe) | To push: `<data>/<class>/<image>` labelled folder. To pull: none | `hub` (`visbench[hub]`) |
| [retrieve.py](retrieve.py) | Zero-shot retrieval: every image queries every other by cosine similarity over pooled features; no training. | `retrieval` | `<data>/<split>/<class>/<image>`; pass `--split ""` if `<data>` holds class folders directly | — |
| [save_probe.py](save_probe.py) | Train, save and reload a probe, then deliberately load it against mismatched features to show that scoring succeeds silently. | `classification` | `<data>/<class>/<image>` labelled folder (e.g. Imagenette) | — |
| [scene_classify.py](scene_classify.py) | Linear-probe place/scene classification (Places365-standard), a separate probe and board from object classification. | `scene_classification` | `<data>/train/<scene>/<image>` and `<data>/val/<scene>/<image>` | — |
| [segment.py](segment.py) | Generic (binary, figure-ground) segmentation; any non-zero mask value is foreground. | `generic_segmentation` | `<data>/{train,val}/images/<stem>.jpg` paired by stem with `masks/<stem>.png` or `.npy` | — |
| [segment_instances.py](segment_instances.py) | Instance segmentation (detect-then-segment) on Pascal VOC 2012; reports mask mAP. | `InstanceSegmentationTask` (constructed directly) | `<data>/VOCdevkit/VOC2012/{JPEGImages,SegmentationObject}` | — |
| [segment_semantic.py](segment_semantic.py) | Semantic (multi-class) pixel segmentation; VOC palette PNGs are read without mode conversion so raw bytes stay class indices. | `semantic_segmentation` | `--voc`: `<data>/VOCdevkit/VOC2012/{JPEGImages,SegmentationClass}` plus official split lists. Default: `<data>/{train,val}/{images,labels}` paired by stem | — |
| [show_panels.py](show_panels.py) | Draw image/target panels (and optionally a prediction column with `--predict-from`) to check that a dense target still lines up with its image; prints no score. | Any drawable probe except `detection` (`--probe`, default `depth`) | `<data>/<split>/<image-dir>/` paired by stem with `<target-dir>/` (must match `--probe`) | — |
| [similarity.py](similarity.py) | Zero-shot mid-level similarity via two-alternative forced choice on NIGHTS human votes; no head or training split. | `similarity` | NIGHTS root; `--split` selects `test_imagenet` or `test_no_imagenet` | — |
| [vehicle_classify.py](vehicle_classify.py) | Linear-probe fine-grained vehicle-model recognition, the subordinate-category counterpart to `classify.py`. | `vehicle_classification` | `<data>/train/<model>/<image>` and `<data>/val/<model>/<image>` | — |
