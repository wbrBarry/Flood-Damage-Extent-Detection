# Flood Damage Extent Detection Using Satellite Imagery and Meta-Attributes

**Raj Shreyas Penukonda · Mark Ahmadi · Baorong Wei**
CMPT 743 course project, Simon Fraser University

> 🏆 **Winner of the Best Poster Award at SFU Industry Showcase Day**

We classify flood damage to individual buildings from a pair of pre-disaster and post-disaster satellite images. On top of the images, we feed the model geospatial **meta-attributes** (elevation, imperviousness, distance to water, rainfall, streamflow, and so on) that describe *why* a location is likely to flood. We extend the DAHiTrA change-detection transformer with new **Difference Blocks** that fuse these attributes into the network. On Hurricane Harvey data from Harris County, Texas, this improves precision by about 10 points and recall by about 3 points over the unmodified DAHiTrA baseline.

## Poster

[![Project poster: click to open the full-resolution PDF](assets/poster.jpg)](Poster.pdf)

*Click the poster to open the full-resolution PDF. The full slide deck is in [`Final Project.pptx`](Final%20Project.pptx).*

---

## Contents

- [Why flood damage assessment matters](#why-flood-damage-assessment-matters)
- [Dataset](#dataset)
- [Methods](#methods)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Future work](#future-work)
- [Acknowledgements](#acknowledgements)

## Why flood damage assessment matters

Floods are among the most damaging natural disasters:

- **1980 to 2009:** about 540,000 deaths (range 510,941 to 568,680), 361,974 injuries, and about 2.8 billion people affected. Inconsistent reporting means these figures are likely underestimates.
- **2003 to 2012:** flood insurance claims in the US averaged nearly **$4 billion per year**.

Fast, accurate maps of building damage support:

- **Optimal resource allocation:** getting resources where they are needed, efficiently.
- **Risk management:** identifying risks and reducing their impact.
- **Strategic aid planning:** sending assistance to the most critical areas first.
- **Post-disaster reconstruction:** planning recovery efforts so communities recover quickly.
- **Long-term preparedness:** building strategies to respond faster to future events.

## Dataset

The data covers two areas of **Harris County, Texas**, before and after **Hurricane Harvey**:

| | Date |
|---|---|
| Pre-disaster imagery | April 3, 2017 |
| Post-disaster imagery | September 2, 2017 |

Each building is labelled with one of four damage classes: **No Damage, Minor Damage, Moderate Damage, Major Damage**. Pixels outside buildings are labelled **Background**.

### Meta-attributes

| Attribute | Type | Source / folder |
|---|---|---|
| Elevation | Static | [`meta_attributes/elevation`](meta_attributes/elevation) |
| Imperviousness (NLCD 2016) | Static | [`meta_attributes/impervious`](meta_attributes/impervious) |
| Height Above Nearest Drainage (HAND) | Static | [`meta_attributes/Height Above Nearest Drainage (HAND)`](meta_attributes/Height%20Above%20Nearest%20Drainage%20(HAND)), 3 m resolution, from [TACC](https://web.corral.tacc.utexas.edu/nfiedata/pin2flood/texas/) |
| Distance to nearest coast | Static | |
| Distance to nearest stream | Static | |
| Rainfall, Aug 24 to 30, 2017 (daily) | Dynamic | |
| Streamflow elevation, Aug 24 to 30, 2017 (daily) | Dynamic | |

Building-level damage labels are in [`PDE_label/`](PDE_label).

### Pre-processing

The satellite images, meta-attributes and labels are aligned by geographic coordinates and cut into **599 slices** with [`rasterio`](https://rasterio.readthedocs.io/). Slices that are unusable because of cloud cover, shadows or missing data are removed, which leaves **321 slices**. These are split roughly 70 / 15 / 15 into train, validation and test sets.

| Class | # slices (original) | # slices (after cleaning) |
|---|---:|---:|
| 0: No Damage | 398 | 297 |
| 1: Minor Damage | 181 | 127 |
| 2: Moderate Damage | 22 | 17 |
| 3: Major Damage | 7 | 5 |
| 4: Background | 599 | 321 |

*(A slice can contain several classes.)* The dataset is **severely imbalanced**: very few slices contain moderate or major damage, and this is the main challenge of the project.

## Methods

### Baselines

**1. U-Net + VGG-16 (two-stage).** A U-Net-based building localizer segments buildings in the pre-disaster image. We extract each building's contour, crop a 75×75 patch around it from the post-disaster image, and classify that patch with VGG-16. Training tricks:
- *Focused dimming*: dim the building's centre so the model also looks at its surroundings.
- *Class weights*: No Damage 0.1, Minor 0.2, Major 0.7, Destroyed 1.2.
- *Data augmentation*: rotations and flips.

**2. DeepLabV3 (ResNet-101).** Atrous spatial pyramid pooling captures objects at several scales. We modified the first convolution to accept any number of input channels, so the pre and post images and the meta-attributes can be stacked as input.

**3. BiT (Bitemporal Image Transformer).** A change-detection transformer that represents high-level change concepts with semantic tokens.

### Our approach: DAHiTrA + Difference Blocks

[DAHiTrA](https://github.com/nka77/DamageAssessment) is a U-Net that applies hierarchical transformers to the *difference* between pre-disaster and post-disaster features at several resolutions, and outputs a 5-class segmentation mask. It works well on xBD, but it **does not use meta-attributes**.

<p align="center"><img src="assets/dahitra_architecture.png" alt="DAHiTrA architecture" width="85%"></p>
<p align="center"><em>DAHiTrA architecture (Kaur et al.).</em></p>

We designed three **Difference Blocks** that bring the static and dynamic meta-attributes into the network:

<table>
<tr>
<td width="50%" align="center"><b>Difference Block 1</b><br>Images go through the original difference path. All attributes go through a separate encoder and decoder, and the two outputs are concatenated.<br><img src="assets/difference_block_1.png" alt="Difference Block 1"></td>
<td width="50%" align="center"><b>Difference Block 2</b><br>Static attributes are stacked with the pre-disaster image and dynamic attributes with the post-disaster image, before differencing.<br><img src="assets/difference_block_2.png" alt="Difference Block 2"></td>
</tr>
<tr>
<td colspan="2" align="center"><b>Difference Block 3</b><br>A second difference path between static and dynamic attributes runs in parallel with the image difference path. The two decoded outputs are concatenated.<br><img src="assets/difference_block_3.png" alt="Difference Block 3" width="60%"></td>
</tr>
</table>

## Results

### DAHiTrA + Difference Blocks (Harvey test set, 100 epochs)

| Model | Accuracy | Precision | Recall | F1 | Precision (no Major) | Recall (no Major) | F1 (no Major) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DAHiTrA baseline | 93.3% | 35.8% | 32.9% | 34.0% | 44.8% | 41.1% | 42.5% |
| **+ Difference Block 1** | **94.0%** | **46.6%** | 35.1% | **37.0%** | **58.2%** | 43.9% | **46.2%** |
| + Difference Block 2 | 92.0% | 37.4% | 33.7% | 34.4% | 46.8% | 42.2% | 43.0% |
| **+ Difference Block 3** | **94.0%** | 46.5% | **35.3%** | 36.3% | 58.1% | **44.2%** | 45.4% |

*"No Major" means the metrics are computed without the Major Damage class, which has only 5 training slices.*

**Summary**
- Difference Blocks 1 and 3 improve **precision by about 10 points** and **recall by about 3 points** over the baseline.
- Difference Block 2, which stacks attributes directly with the images, performs about the same as the baseline.
- Leaving out the very rare Major Damage class raises precision by a further 9 to 12 points and recall by about 9 points.

### Other baselines

| Model | Setting | Accuracy | Precision | Recall | F1 | IoU |
|---|---|---:|---:|---:|---:|---:|
| U-Net + VGG-16 | per-building patch classification | 95.9% | 70.5% | 38.5% | 49.8% | |
| DeepLabV3 | 50 epochs, without meta-attributes | | 37.3% | 37.7% | 37.2% | |
| DeepLabV3 | 50 epochs, with all meta-attributes | | 37.6% | 38.1% | 37.6% | |
| BiT | with meta-attributes | | 45.1% | 41.6% | 43.3% | 27.8% |

*The U-Net + VGG pipeline classifies cropped building patches instead of segmenting pixels, so its numbers are not directly comparable with the segmentation models. Its building-localization stage alone reaches 99.6% accuracy and 96.4% F1.*

### Qualitative results

**Difference Block 3** on test slices (rows: pre-disaster, post-disaster, prediction, ground truth):

![Difference Block 3 predictions](assets/results_db3.jpg)

**Difference Block 3 vs. the DAHiTrA baseline.** Difference Block 3 recovers more of the damaged buildings (coloured) in the right-hand slice:

![Difference Block 3 vs baseline](assets/db3_vs_baseline.jpg)

## Repository structure

```
.
├── DAHitRa/                          # DAHiTrA code base, adapted for the Harvey dataset + meta-attributes
│   ├── main_cd.py                    #   training entry point (trains, then evaluates on the test split)
│   ├── eval_cd.py, demo.py           #   evaluation / inference
│   ├── data_config.py                #   dataset root paths (Harvey -> ./data/harvey)
│   ├── datasets/CD_dataset.py        #   HarveyDataset: loads images, labels and all meta-attributes
│   ├── models/                       #   networks (newUNetTrans = DAHiTrA), trainer, losses
│   ├── checkpoints/                  #   trained weights (best_ckpt.pt) for each experiment
│   ├── vis/, vis2/                   #   prediction visualizations saved during training
│   └── xBD_code/                     #   original xBD training code from DAHiTrA
├── meta_attributes/                  # elevation, imperviousness and HAND rasters (+ data dictionary)
├── PDE_label/                        # building damage labels (0-3) and versions with background (4)
├── align_image.py                    # reproject and align rasters to a common CRS, cut into slices
├── assign_background_label.py        # mark no-data pixels as the Background class (4)
├── modify_pde_label_to_pre_msk.py    # derive building/background masks from labels
├── prepare_train_test_directories.py # remove unusable slices, build train/val/test folders
├── test_indices.txt, val_indices.txt # slice indices used for the test and validation splits
├── dataloader.py                     # HarveyData dataset for the DeepLabV3 experiments
├── deeplabv3.py, DeepLabV3.ipynb     # DeepLabV3 baseline
├── UNet stuff.ipynb                  # U-Net building localization baseline
├── VGG_meta_attribute_classifier.ipynb # VGG-16 per-building damage classifier
├── Poster.pdf                        # award-winning poster
├── Final Project.pptx                # presentation slides
└── assets/                           # images used in this README
```

### Checkpoints

`DAHitRa/checkpoints/` contains the best checkpoint from each experiment (256×256 inputs, batch size 8, lr 0.001 with a linear policy):

| Folder prefix | Description |
|---|---|
| `newUNetTrans_Harvey_..._cemultiloss` | DAHiTrA, cross-entropy loss, 200 epochs |
| `nometa_newUNetTrans_Harvey_..._dicefocalloss` | DAHiTrA without meta-attributes, dice + focal loss |
| `metastacked_newUNetTrans_Harvey_..._dicefocalloss` | meta-attributes stacked with the images |
| `metastaticdynamic_newUNetTrans_Harvey_..._dicefocalloss` | separate static and dynamic meta-attribute branches |

## Getting started

### Requirements

The code was developed with Python 3 and PyTorch. The main dependencies are:

```bash
pip install torch torchvision numpy rasterio einops scikit-learn scikit-image matplotlib pillow opencv-python tqdm
```

### Prepare the data

1. Align the rasters and cut them into slices with `align_image.py`, then assign the background class with `assign_background_label.py`.
2. Run `prepare_train_test_directories.py`. It removes the unusable slices and builds `dataset/{training,val,testing}/` folders, each with these subfolders:

   ```
   pre_img/  post_img/  PDE_labels/  pre_msk/
   elevation/  hand/  imperviousness/  distance_to_coast/  distance_to_stream/
   rain/{824..830}/  stream_elev/{824..830}/
   ```

3. For DAHiTrA, place the splits at `DAHitRa/data/harvey/{train,val,test}/` (see `DAHitRa/data_config.py`).

### Train and evaluate DAHiTrA on Harvey

```bash
cd DAHitRa
python main_cd.py \
  --dataset HarveyDataset --data_name Harvey \
  --net_G newUNetTrans --n_class 5 \
  --img_size 256 --batch_size 8 \
  --loss dice+focal \
  --lr 0.001 --lr_policy linear --max_epochs 100 \
  --project_name my_harvey_run
```

`main_cd.py` trains the model, writes checkpoints to `checkpoints/<project_name>/` and visualizations to `vis/<project_name>/`, and then evaluates on the test split.

> **Note:** `DAHitRa/Labelbox_ExportLabels.ipynb` reads the Labelbox API key from the `LABELBOX_API_KEY` environment variable.

## Future work

- Use **cumulative rainfall** and the **highest stream elevation** instead of separate inputs for each day of the 7-day period.
- Experiment further with **class weights**. Limited tests suggested they boost precision and recall at some cost to accuracy.
- Apply **data augmentation** to the under-represented Moderate and Major Damage classes.

## Acknowledgements

- **DAHiTrA:** Kaur et al., *DAHiTrA: Damage Assessment Using a Novel Hierarchical Transformer Architecture*, Computer-Aided Civil and Infrastructure Engineering. [Paper](https://onlinelibrary.wiley.com/doi/10.1111/mice.12981) · [arXiv](https://arxiv.org/abs/2208.02205) · [Code](https://github.com/nka77/DamageAssessment) (MIT License, see [`DAHitRa/LICENSE.md`](DAHitRa/LICENSE.md))
- **BiT:** H. Chen, Z. Qi, Z. Shi. *Remote Sensing Image Change Detection with Transformers.* [Code](https://github.com/justchenhao/BIT_CD)
- **xView2 first-place solution** by vdurnov (MIT License, see [`DAHitRa/xBD_code/LICENSE`](DAHitRa/xBD_code/LICENSE))
- **HAND data:** [Height Above Nearest Drainage for Texas, TACC](https://web.corral.tacc.utexas.edu/nfiedata/pin2flood/texas/)
- Thanks to Simon Fraser University and the organizers of the SFU Industry Showcase Day.
