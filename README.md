# Paired Flow Matching for CBCT-to-sCT Synthesis

Results verified through 4 December 2026.

The model translates a cone-beam CT (CBCT) slice into a synthetic CT (sCT) slice in Hounsfield units (HU). The five-region checkpoint reached **89.60 HU** mean absolute error (MAE) on the held-out test split, compared with **213.10 HU** for the CBCT input. These are equal-weight averages across anatomical regions. The checkpoint recorded in [CURRENT_MODEL.json](CURRENT_MODEL.json) is the separately trained head-and-neck model used for the 180-volume batch inference run.

## Algorithm and computation

### Paired input preparation

Each supervised example contains a spatially aligned CT slice, a CBCT slice and a binary body mask. The multisite preparation step checks that CT, CBCT and mask share the same voxel grid. It retains slices with at least 2,000 foreground mask pixels and preserves their original slice indices. Patients are assigned to a single split before slices are sampled. For multisite training, each draw selects an anatomical region uniformly, then a patient uniformly within that region, then a retained slice uniformly for that patient.

Multisite preparation preserves signed HU and subtracts 1,024 from nonnegative volumes whose stored air baseline is consistent with zero. Ambiguous cases require a reviewed conversion rule. The December batch inference script used a separate rule for its input collection, recorded below.

The full in-plane field of view is resized to 256 × 256 with antialiasing. Image intensities are clipped and mapped to `[-1, 1]` with the checkpoint's HU bounds.

$$
u(h)=2\frac{\operatorname{clip}(h,h_{\min},h_{\max})-h_{\min}}{h_{\max}-h_{\min}}-1.
$$

The multisite checkpoint uses **−1,024 to 2,048 HU**. The head-and-neck checkpoint uses **−1,024 to 1,024 HU**. During training, random Gaussian noise and a brightness offset are applied to the CBCT slice before scaling. The network processes slices independently, with one image channel and a time input.

Sources [multisite preparation](multisite/prepare_multisite.py), [transforms](sCT/src/dataset/transform.py), [multisite configuration](checkpoints/synthRAD_multisite/EdgePelvic/FlowMatch/synthRAD_multisite_paired_v1/effective_config.yaml).

### Velocity learning

Let $x_0$ be the normalized CBCT and $x_1$ its paired normalized CT. For each example, sample $t$ uniformly on $[0,1]$. The paired conditional flow matcher uses zero path noise and a straight interpolation.

$$
x_t=(1-t)x_0+tx_1,\qquad v^*(x_t,t)=x_1-x_0.
$$

A time-conditioned 2D U-Net predicts $v_\theta(x_t,t)$. It uses 64 base channels, channel multipliers `[1, 1, 2, 2, 4, 4]`, two residual blocks per stage, attention at 16-pixel resolution, four attention heads and dropout of 0.1. The body mask weights the training loss.

$$
w_p=m_p+0.1(1-m_p),\qquad
\mathcal L=\frac{1}{B}\sum_{b=1}^{B}
\frac{\sum_p w_{bp}\left[v_\theta(x_{t,b},t_b)_p-(x_{1,b}-x_{0,b})_p\right]^2}
{\max(1,\sum_p w_{bp})}.
$$

The multisite run used Adam with an initial learning rate of $10^{-4}$, eight slices per batch and 800 batches per epoch for 100 epochs. Gradients were clipped to norm 1.0. The best checkpoint was selected by the lowest full-validation region-macro MAE. Sampled validation and full validation used separate checkpoint criteria.

Sources [flow-matching model](sCT/src/model/flow_matching/flow_matching_model.py), [multisite trainer](multisite/train_multisite.py).

### Synthesis and scoring

Inference starts at the normalized CBCT itself. The solver evaluates 20 evenly spaced time points from 0 to 1, giving 19 explicit Euler updates.

$$
x^{(k+1)}=x^{(k)}+\frac{1}{19}v_\theta\left(x^{(k)},\frac{k}{19}\right),
\qquad k=0,\ldots,18.
$$

The final state is clipped to `[-1, 1]`, converted back to HU with the inverse scaling and resized to the original in-plane grid. The volume inference tool writes float32 sCT while preserving the input slice count and spatial metadata.

For paired tests, MAE is the sum of absolute HU errors inside the body mask divided by the number of included voxels for each patient. Predictions are evaluated on the original image grid against the reference CT in raw HU. A region mean averages patients equally. The multisite macro score averages the five region means equally. The head-and-neck evaluation also reports signed mean error, RMSE, PSNR and masked 2D spatial SSIM. PSNR and SSIM use a fixed data range of 2,048 HU.

Sources [Euler solver](sCT/src/model/flow_matching/fast_euler.py), [multisite evaluator](multisite/fast_validation.py), [head-and-neck metrics](sCT/src/research_eval.py).

## Results

### Five-region model

The dataset contains 1,134 patients and 104,005 retained paired slices. The patient split is 906 training, 114 validation and 114 test. The epoch-100 `best.pth` reached **91.90 HU** on full validation (10,219 slices) and **89.60 HU** on held-out testing (10,310 slices).

| Region | Test patients | Test slices | CBCT MAE (HU) ↓ | sCT MAE (HU) ↓ | Patients with lower MAE |
|---|---:|---:|---:|---:|---:|
| Abdomen | 26 | 1,706 | 183.52 | 98.93 | 25/26 |
| Brain | 18 | 3,510 | 211.60 | 65.68 | 18/18 |
| Head and neck | 26 | 1,861 | 202.86 | 111.54 | 26/26 |
| Pelvis | 18 | 1,381 | 281.60 | 68.45 | 18/18 |
| Thorax | 26 | 1,852 | 185.90 | 103.39 | 24/26 |
| **Region macro average** | **114 total** | **10,310 total** | **213.10** | **89.60** | **111/114** |

The macro-average reduction was **123.50 HU (57.95%)**. The recorded evaluation took **34.0 min** with FP32 inference, batch size 16 and two data-loading workers. This duration includes data loading, native-grid restoration and metric computation.

Sources [patient splits](sCT/data/synthRAD_multisite_v1/summary.json), [epoch-100 validation](checkpoints/synthRAD_multisite/EdgePelvic/FlowMatch/synthRAD_multisite_paired_v1/valid_epoch_0100.json), [held-out results](checkpoints/synthRAD_multisite/EdgePelvic/FlowMatch/synthRAD_multisite_paired_v1/evaluation_test_epoch_0100_1795513444985786566.json).

### Head-and-neck model

The epoch-65 checkpoint recorded **109.19 HU** validation MAE. The held-out head-and-neck test comprises 26 patients and 1,861 retained slices.

| Image or model | MAE (HU) ↓ | RMSE (HU) ↓ | PSNR (dB) ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|
| CBCT input | 201.68 | 283.89 | 17.29 | 0.3085 |
| Earlier model, matched evaluation | 127.27 | 222.14 | 19.42 | 0.4758 |
| Paired flow matching, epoch 65 | **107.80** | **201.51** | **20.24** | **0.5631** |

All 26 patients improved in MAE relative to the earlier model. The paired mean change was −19.48 HU, with a patient-bootstrap 95% interval of −23.76 to −15.61 HU. In a separate single-case test after rigid registration and common-field-of-view preprocessing, MAE changed from 86.66 to 82.64 HU and SSIM from 0.5609 to 0.6135 over 82 slices.

Sources [head-and-neck test](eval_results/synthRAD_HN_paired_v2_test/summary.json), [matched comparison](eval_results/final_comparison/summary.json), [external case](eval_results/external_rigid_then_synthesis_best65_20261103/summary.json).

### December batch inference

The 3 December batch used the **head-and-neck epoch-65 checkpoint** across 180 volumes and 18,049 slices. The 180 volumes comprised 40 abdomen, 30 brain, 40 head and neck, 30 pelvis and 40 thorax cases. Both GPU shards completed all 90 assigned cases. The geometry audit passed for all 180 sCT volumes. The current output directory contains 120 MetaImage files and 60 NIfTI files. Median processing time was **31.69 s per volume**, including reading, transformation, synthesis, restoration and writing.

In this batch, 160 inputs retained their signed HU values and 20 used a −1,000 offset, following the input-specific rule in the batch script. The output audit records geometry and intensity summaries. The paired accuracy tables above come from separate evaluations against reference CT.

Sources [batch inference script](external_inference_tools/fm_batch_infer.py), [shard 0 log](logs/fm_s0.log), [shard 1 log](logs/fm_s1.log), [geometry audit](test_dataset/ouput/_logs/verify.json).

## Reproduce the multisite test evaluation

Run this command from the project root on server 109.

```bash
bash train_multisite.sh --skip-prep --gpu 1 --evaluate test \
  --model-file best.pth --eval-batch-size 16 --eval-workers 2
```

The command evaluates the existing checkpoint against the cached patient split and writes an evaluation JSON in the experiment directory. The experiment configuration records the model HU range and the data and split manifest hashes.
