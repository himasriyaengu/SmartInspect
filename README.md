# SmartInspect

**Industrial defect detection and localization with frozen vision models.** How many normal examples does a model need to recognize a defect? We compared DINOv3, DINOv2, and WideResNet on 15 MVTec AD categories across 450 runs.

![Image and pixel AUROC by number of normal reference images](reference_count_comparison.png)

## Results

Macro AUROC (%) with all normal training images as references. Higher is better.

| Backbone | Image detection | Pixel localization |
| --- | ---: | ---: |
| DINOv2-small | **96.83** | **96.36** |
| DINOv3 ViT-S/16 | 96.79 | 94.92 |
| WideResNet-50-2 | 95.87 | 95.23 |

DINOv2 led both averages at every reference count. With all references, its image AUROC was only 0.04 percentage points above DINOv3, while its pixel AUROC was 1.44 points higher. The image gap alone does not establish statistical superiority.

[Macro results](results/macro_summary.csv) · [Category breakdown](results/category_summary.csv) · [Individual runs](results/runs.csv) · [Experiment notebook](SmartInspect_Experiment_Runner.ipynb)

## How it works

1. Resize each image to 224 × 224 and extract spatial features with a frozen backbone.
2. Store normalized patch descriptors from normal images in a reference bank. Here, **k** means the number of reference images, not the number of neighbors.
3. Score each test patch by its Euclidean distance to the nearest reference descriptor. Upsample to the original resolution and smooth with a Gaussian (σ = 4 pixels).
4. Use the maximum map value for image detection and evaluate localization against pixel masks. Average seeds within each category, then weight all categories equally.

Small defects remain difficult: WideResNet reached 74.36% image AUROC on screws even with all references. Feature grid size and resize interpolation differ across models, so this comparison does not isolate architecture alone.

## Verify the saved results on CPU

From the repository root:

```bash
python -m pip install -r requirements-analysis.txt
python analyze_results.py
```

The script reads the 450 pairs of metrics and image scores directly from [the compressed results](results/evaluations.zip), recomputes image AUROC, checks for duplicate runs, and writes the macro summary. Pixel AUROC uses recorded values because the dense maps were temporary. AUROC measures ranking, not classification accuracy.

## Reproduce experiments
1. Upload the notebook to Google Colab and select a GPU runtime. The recorded runs used Tesla T4.
2. Run the dependency cell BEFORE imports. It pins transformers==5.20.2. Restart the kernel if a different version was already imported.
3. Mount Google Drive and log into a Hugging Face account approved for facebook/dinov3-vits16-pretrain-lvd1689m.
4. Run configuration/download and definition cells in order. Full defaults are 15 categories, three backbones, k=1/4/16/all, seeds 42/43/44 (all uses 0).
5. Run the experiment loop. DATA_ROOT defaults to /content/mvtec_ad; OUTPUT_ROOT defaults to /content/drive/MyDrive/SmartInspect/runner_v1. For an independent run choose a new output root. The community dataset mirror is foersben/mvtec-ad.
6. Export the completed results. Existing settings are reused only if their signatures match. Do not bypass version mismatch errors.

## Resume / memory
For a subset, edit CATEGORIES and BACKBONES in the configuration cell before the loop. Keep protocol and versions identical when resuming. Native-resolution exact pixel AUROC can exhaust system RAM, even with memory maps. Resume one category at a time if needed; an unfinished setting reruns. Full-run peak memory has not been reduced in this cleaned notebook.

## Recorded environment
Python runtime was Colab; exact Python patch version was not recorded. torch2.14.1+cu130, torchvision0.29.1+cu130, transformers5.20.2, numpy2.4.6, scipy1.16.3, scikit-learn1.6.1. Additional imports: pandas, matplotlib, Pillow, tqdm, huggingface_hub. Their exact versions were not captured, so the supplied installation cell is not a complete environment lock. The cleaned notebook was syntax-checked but was not rerun end-to-end after cleanup. Core feature extraction, scoring and evaluation source was preserved.

## Attribution

Team: Himasriya Engu, Nihal Koppu, Tharun Reddy Mettukuru, and Sarayu Panditi. AI tools assisted with integration, troubleshooting, results checks, and writing.

Dataset: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad). The dataset and pretrained weights are not included.

AnomalyDINO: https://arxiv.org/abs/2405.14529
DINOv3: https://arxiv.org/abs/2508.10104
Models: Meta / Hugging Face; WideResNet implementation: torchvision.
