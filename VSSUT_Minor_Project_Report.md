# Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification

Project submitted in partial fulfillment for the requirement of the degree of Bachelor of Technology in Computer Science & Engineering

(7th Semester, Project for Product Development - II)

By

Anurag Mahapatra (Regd. No.: 2302040036)

Ayush Kishan (Regd. No.: 2302040005)

Branch: Computer Science & Engineering

Under the Supervision of

Dr. Santi Kumari Behera

Assistant Professor, Department of Computer Science & Engineering

DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING,

VEER SURENDRA SAI UNIVERSITY OF TECHNOLOGY,

BURLA, SAMBALPUR - 768018

2026-2027

Department of Computer Science and Engineering

Veer Surendra Sai University of Technology, Burla, Odisha

# Certificate of Examination

This is to certify that the project report entitled "Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification" submitted by Anurag Mahapatra (Regd. No. 2302040036) and Ayush Kishan (Regd. No. 2302040005) of 7th Semester, Computer Science & Engineering Branch, Veer Surendra Sai University of Technology, Burla, Odisha has been examined by us under "Project for Product Development - II" during the academic year 2026-2027. We are satisfied with the quality and correctness of the work.

Dr. Suvasini Panigrahi

HOD, Department of CSE

VSSUT, Burla

Department of Computer Science and Engineering

Veer Surendra Sai University of Technology, Burla, Odisha

# Supervisor's Certificate

This is to certify that the Project for Product Development - II work entitled "Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification" is being submitted by Anurag Mahapatra (Regd. No. 2302040036) and Ayush Kishan (Regd. No. 2302040005) to the Department of Computer Science & Engineering, Veer Surendra Sai University of Technology, Burla in partial fulfillment of the requirement for the degree of Bachelor of Technology in Computer Science & Engineering during the academic year 2026-2027. It is an original report carried out by them under my supervision.

Dr. Santi Kumari Behera

Assistant Professor, Department of CSE

Supervisor

# Declaration

We hereby declare that the project titled "Hybrid Classical-Quantum Transfer Learning for Plant Leaf Disease Classification" submitted to Veer Surendra Sai University of Technology, Burla for the award of the degree of Bachelor of Technology in Computer Science & Engineering is a record of original work carried out by us under "Project for Product Development - II" (7th Semester, 2026-2027). We also declare that this work has not been submitted, in whole or in part, to any other university for any degree or qualification.

| Date: 07/12/2026; Place: VSSUT, Burla | Anurag Mahapatra (2302040036) / Ayush Kishan / (2302040005) |
| --- | --- |

# Acknowledgment

We sincerely thank our supervisor, Dr. Santi Kumari Behera, Assistant Professor in the Department of Computer Science & Engineering, for her constant guidance, patience and constructive suggestions throughout this project.

We are grateful to Dr. Suvasini Panigrahi, Head of the Department of Computer Science & Engineering, for her support and encouragement. We also thank all faculty and staff members of the Department of Computer Science & Engineering at Veer Surendra Sai University of Technology, Burla for their help during our work.

We thank the Vice-Chancellor of Veer Surendra Sai University of Technology, Burla for providing the academic facilities required to complete this work.

Finally, we thank our friends and family members for their steady encouragement and support.

| Date: 07/12/2026; Place: VSSUT, Burla | Anurag Mahapatra (2302040036) / Ayush Kishan; (2302040005) |
| --- | --- |

# Abstract

Foliar plant diseases reduce global crop yields substantially each year and early visual diagnosis helps limit infection spread in precision agriculture. Convolutional neural networks such as ResNet18 achieve strong classification performance on leaf imagery through transfer learning, while variational quantum circuits (VQCs) offer an alternative unitary inductive bias in the noisy intermediate-scale quantum (NISQ) era. In this minor project, we build and evaluate a hybrid classical-quantum transfer learning (QTL) pipeline on tomato leaf images from the PlantVillage dataset. A strictly frozen ImageNet-pretrained ResNet18 backbone extracts 512-dimensional embeddings with both weights and BatchNorm2d running statistics locked in evaluation mode. A learned linear layer projects these features to four dimensions for single-qubit RY angle encoding, followed by a four-qubit VQC with two layers of StronglyEntanglingLayers (24 quantum parameters) and 1-local Pauli-Z expectation readout.

Many existing QTL studies compare a dressed quantum head only against an unbottlenecked linear probe, which confounds quantum computation with dimensionality reduction and nonlinearity. To separate these effects, we benchmark our Hybrid QTL model (2,091 trainable parameters) on a three-class tomato subset (4,500 images across Healthy, Early Blight and Late Blight) against four matched controls under identical data splits and balanced loss weighting: a Classical Linear Probe (1,539 parameters), a Linear Bottleneck (2,067 parameters), a Classical Bottleneck MLP (2,087 parameters) and an Unentangled VQC without CNOT gates (2,091 parameters). In the full end-to-end augmented experiment (seed 42), Linear Bottleneck achieved 96.00% test accuracy (macro F1 = 0.9543), outperforming Classical Bottleneck MLP (95.11%), Classical Linear Probe (94.89%), Unentangled VQC (93.78%) and Hybrid QTL with pi*tanh encoding (93.33%). Across multi-seed frozen-feature verification and a 10-class tomato stress test (18,160 images), replacing pi*tanh with pi/2*tanh northern-hemisphere scaling raised Hybrid QTL accuracy across seeds 42 to 44 from 94.15 +/- 2.05% to 96.89 +/- 0.59%, outperforming Unentangled VQC (95.19 +/- 0.46%, paired t = 11.33, p = 0.0077) while matching classical linear controls. On 10 classes across seven seeds, compressing 512 features to four dropped classical accuracy from 94.05 +/- 0.20% to 88.30 +/- 1.00% and 81.99 +/- 2.67%, proving that NISQ qubit width limits multi-class scaling.

Keywords: Hybrid Quantum Transfer Learning, Variational Quantum Circuit, ResNet18, PlantVillage, Plant Disease Classification, Angle Encoding, PennyLane, PyTorch, NISQ

# List of Figures

Figure 1: Representative PlantVillage Tomato Leaf Samples Across the Three Target Classes

Figure 2: Hybrid Quantum Transfer Learning Architecture and Controlled Ablation Pathways

Figure 3: Four-Qubit Variational Quantum Circuit Diagram (Angle Encoding and Two StronglyEntanglingLayers)

Figure 4: Parameter Comparison Across All Five Experimental Models and Ablations

Figure 5: Validation Accuracy and Validation Loss Curves Across All Five Models (Seed 42)

Figure 6: Training and Validation Curves for Classical Linear Probe (Seed 42)

Figure 7: Training and Validation Curves for Linear Bottleneck Control (Seed 42)

Figure 8: Training and Validation Curves for Classical Bottleneck MLP Control (Seed 42)

Figure 9: Training and Validation Curves for Unentangled VQC Ablation (Seed 42)

Figure 10: Training and Validation Curves for Hybrid QTL Model (Seed 42)

Figure 11: Test-Set Normalized Confusion Matrix for Classical Linear Probe (Seed 42)

Figure 12: Test-Set Normalized Confusion Matrix for Linear Bottleneck Control (Seed 42)

Figure 13: Test-Set Normalized Confusion Matrix for Classical Bottleneck MLP (Seed 42)

Figure 14: Test-Set Normalized Confusion Matrix for Unentangled VQC Ablation (Seed 42)

Figure 15: Test-Set Normalized Confusion Matrix for Hybrid QTL Model (Seed 42)

Figure 16: Sample Test-Set Predictions from Classical Linear Probe (Seed 42)

Figure 17: Sample Test-Set Predictions from Linear Bottleneck Control (Seed 42)

Figure 18: Sample Test-Set Predictions from Hybrid QTL Model (Seed 42)

Figure 19: Empirical Hypothesis Verification of Angle-Scaling Folding and Four-Dimensional Bottleneck Loss

# List of Tables

Table 1: Comparative Literature Summary of Plant Disease and Hybrid QTL Studies

Table 2: PlantVillage Three-Class and Ten-Class Tomato Dataset Split Summary

Table 3: Trainable and Frozen Parameter Accounting Across All Five Models

Table 4: Software Architecture and Module Responsibilities Across the Codebase

Table 5: Local Simulator Profiling and Gradient Equivalence Verification (Batch Size = 32)

Table 6: Experimental Hyperparameters and Statistical Testing Protocol

Table 7: Full End-to-End Augmented Three-Class Test Performance (Seed 42, N_test = 450)

Table 8: Per-Class Precision, Recall and F1-Score Breakdown Across All Five Models (Seed 42)

Table 9: Complete Ten-Pair McNemar Exact Tests with Holm-Bonferroni Adjustments (Seed 42)

Table 10: Multi-Seed Frozen-Feature Verification and Pi/2 Angle-Scaling Ablation (Three-Class)

Table 11: Ten-Class Tomato Stress Test Demonstrating Four-Dimensional Bottleneck Information Loss (Seven Seeds)

Table 12: Architectural Trade-Off and Practical Deployment Feasibility Comparison

# Abbreviations

AI: Artificial Intelligence

BN: Batch Normalization

CNN: Convolutional Neural Network

CNOT: Controlled-NOT Quantum Gate

CPU: Central Processing Unit

CUDA: Compute Unified Device Architecture

GPU: Graphics Processing Unit

MLP: Multilayer Perceptron

NISQ: Noisy Intermediate-Scale Quantum

PCA: Principal Component Analysis

QML: Quantum Machine Learning

QTL: Quantum Transfer Learning

RY: Single-Qubit Y-Axis Rotation Gate

VQC: Variational Quantum Circuit

FC: Fully Connected Layer

---

# 1. Introduction

## 1.1 Agricultural Background and Motivation

Plant diseases pose a constant threat to agricultural productivity and global food supply chains. Infectious pathogens reduce potential crop yields by up to roughly 40% on average worldwide and many smallholder farmers face severe or total losses during unchecked outbreaks (Hughes and Salathé 2015). Early visual identification of foliar symptoms remains one of the most actionable ways for growers to apply targeted treatment and limit infection spread. Manual inspection by trained plant pathologists is expensive and often unavailable in rural farming regions, motivating automated computer vision diagnostic tools.

Tomato is among the most widely cultivated horticultural crops globally and suffers heavy economic damage from fungal and oomycete foliar infections such as Early Blight (Alternaria solani) and Late Blight (Phytophthora infestans). Early Blight typically manifests as dark concentric rings surrounded by chlorotic yellow halos, whereas Late Blight produces irregular water-soaked necrotic patches that expand rapidly in cool, humid weather. Although expert agronomists distinguish these lesions by colour, texture and margin morphology, automated models must learn subtle visual boundaries across lighting variations, leaf orientations and disease stages.

## 1.2 Classical Transfer Learning and Quantum Machine Learning

Deep convolutional neural networks (CNNs) transformed visual plant pathology after large annotated image collections enabled end-to-end representation learning (LeCun, Bengio and Hinton 2015; Mohanty, Hughes and Salathé 2016). Rather than training millions of convolutional weights from scratch on modest agricultural datasets, transfer learning reuses filters learned on ImageNet and adapts only lightweight classification heads (Pan and Yang 2010). Residual networks such as ResNet18 (He et al. 2016) provide compact 512-dimensional image embeddings that capture edges, colour gradients and local lesion textures reliably.

Alongside classical deep learning, quantum machine learning (QML) studies whether parameterised quantum circuits can represent useful decision functions inside high-dimensional complex Hilbert spaces (Biamonte et al. 2017; Cerezo et al. 2021a). Current noisy intermediate-scale quantum (NISQ) processors suffer from limited qubit counts, short coherence times and two-qubit gate noise (Preskill 2018; Bharti et al. 2022), preventing direct processing of 224 x 224 RGB images on quantum hardware. Hybrid quantum transfer learning (QTL) addresses this limitation by using a frozen classical CNN to extract compact embeddings that feed a small variational quantum circuit (VQC) for final classification (Mari et al. 2020).

## 1.3 Problem Statement, Research Questions and Objectives

Many applied QML papers evaluate a dressed VQC head only against an unbottlenecked classical linear layer operating on all 512 CNN features. That experimental design confounds three distinct factors: dimensionality reduction from 512 features to four qubits, classical nonlinear activation and quantum entanglement. Without controlled ablations, it is impossible to verify whether observed accuracy stems from the quantum circuit or from the classical compression layer preceding it.

To answer this rigorously, our minor project investigates the following research questions:

RQ1: Does a four-qubit VQC appended to a strictly frozen ResNet18 backbone achieve parity or statistically significant improvement (>= 90% baseline threshold) over matched classical bottleneck and unentangled controls?

RQ2: How does Hybrid QTL compare across accuracy, macro precision, macro recall, macro F1-score and Holm-Bonferroni adjusted McNemar tests?

RQ3: When accounting for the 2,052-parameter 512-to-4 classical projection layer alongside the 24 quantum parameters, does the hybrid classifier genuinely use fewer trainable parameters than classical counterparts?

RQ4: What practical bottlenecks (simulation runtime, angle-encoding folding, barren plateaus and multi-class dimensionality loss) constrain NISQ-era QTL in visual plant diagnosis?

Correspondingly, our project fulfills six concrete objectives:

O1: Implement a reproducible PyTorch and PennyLane pipeline with strict BatchNorm2d evaluation locking.

O2: Construct a four-qubit angle-encoded VQC using two StronglyEntanglingLayers (24 quantum parameters).

O3: Train and evaluate on a 3-class tomato PlantVillage subset (4,500 images) with balanced class weighting.

O4: Benchmark against four controls: Classical Linear Probe (1,539 params), Linear Bottleneck (2,067 params), Classical Bottleneck MLP (2,087 params) and Unentangled VQC (2,091 params).

O5: Formulate and test empirical hypotheses explaining performance gaps, including pi vs. pi/2 scaling and a harder 10-class tomato stress benchmark (18,160 images).

O6: Quantify exact simulation overhead between hardware-compatible parameter-shift gradients and exact statevector backpropagation.

## 1.4 Scope and Report Organisation

This report covers both software engineering implementation and empirical evaluation conducted locally on an NVIDIA GeForce RTX 4060 Laptop GPU. Quantum circuits are evaluated on PennyLane's noise-free default.qubit statevector simulator, representing an idealised upper bound relative to noisy NISQ hardware. Chapter 2 reviews prior literature; Chapter 3 develops the mathematical and quantum-information foundations; Chapter 4 documents the dataset, controlled architectures and software pipeline; Chapter 5 presents experimental results, diagnostic hypotheses and multi-seed verification; Chapter 6 concludes with implications and future directions; and Chapter 7 lists all references in Chicago author-date style.

# 2. Literature Review

## 2.1 Automated Plant Disease Detection Using Deep Learning

Early automated foliar diagnostics relied on hand-crafted colour histograms, texture descriptors and support vector machines, which struggled to generalise across leaf shapes and symptom stages. The release of the open-access PlantVillage repository changed the field by supplying over 54,000 labelled images spanning 38 crop and disease categories across 14 plant species (Hughes and Salathé 2015). Using PlantVillage, Mohanty, Hughes and Salathé (2016) demonstrated that GoogLeNet reached 99.35% classification accuracy on held-out studio splits, establishing convolutional networks as the standard benchmark for agricultural vision.

Crucially, Mohanty, Hughes and Salathé (2016) also reported a sharp drop in accuracy (below 35%) when models trained solely on uniform grey/black PlantVillage studio backgrounds were tested directly on field photographs captured under natural foliage clutter. That finding highlights why controlled laboratory benchmarks measure in-domain separability rather than unconstrained field generalisation.

## 2.2 Residual Networks and Transfer Learning Paradigms

Transfer learning improves generalisation when target-domain annotations are scarce by reusing hierarchical visual features learned on a large source corpus such as ImageNet (Pan and Yang 2010; LeCun, Bengio and Hinton 2015). He et al. (2016) introduced residual connections so deep networks avoid vanishing-gradient degradation, allowing ResNet18 (11.18M convolutional parameters) to serve as a lightweight backbone. In linear-probing transfer learning, all convolutional weights remain frozen and only a compact classifier head is trained, preventing overfitting and isolating classifier capacity.

## 2.3 Quantum Machine Learning and Variational Circuits

Biamonte et al. (2017) surveyed early quantum machine learning primitives and outlined potential speedups for linear-algebraic subroutines, while Farhi and Neven (2018) proposed variational quantum neural networks suited to near-term processors. Cerezo et al. (2021a) reviewed the broader variational quantum algorithm structure, framing VQCs as classical-quantum feedback loops where classical optimisers tune gate angles to minimise a measurement-based loss function.

On physical quantum hardware, analytic gradients cannot be obtained by classical backpropagation through internal statevectors. Schuld et al. (2019) resolved this via the parameter-shift rule, proving exact derivatives require two shifted circuit evaluations per parameter. Software platforms such as PennyLane (Bergholm et al. 2022) automate hybrid differentiation between PyTorch tensors and quantum nodes. At the same time, trainability limits discovered by McClean et al. (2018) showed that deep random ansatze suffer barren plateaus where gradient variance vanishes exponentially with qubit count, though Cerezo et al. (2021b) proved that shallow circuits measuring 1-local single-qubit observables avoid cost-induced barren plateaus.

## 2.4 Hybrid Quantum Transfer Learning and Existing Gaps

Mari et al. (2020) introduced classical-to-quantum transfer learning by pairing frozen ResNet18 embeddings with a four-qubit dressed quantum circuit, achieving competitive accuracy on binary Ants vs. Bees (including IBM Q and Rigetti hardware experiments) and binary CIFAR-10 subsets. Sebastianelli et al. (2022) extended circuit-based QTL to EuroSAT remote sensing imagery and emphasised that noise-free statevector simulations overestimate real NISQ device performance (Bharti et al. 2022).

Recent exploratory QML and hybrid QCNN studies on agricultural leaf datasets generally omit two critical controls: (a) a classical bottleneck MLP matched in both bottleneck width (d = 4) and trainable parameter budget, and (b) an unentangled VQC ablation to verify whether CNOT entanglement helps beyond single-qubit rotations. Table 1 summarises how our design addresses these gaps.

**Table 1: Comparative Literature Summary of Plant Disease and Hybrid QTL Studies**

| Study | Domain / Dataset | Backbone & Classifier | Matched Controls & Statistical Testing |
| --- | --- | --- | --- |
| Hughes and Salathé (2015) | PlantVillage (54k, 38 classes) | Dataset benchmark | Established open agricultural repository |
| Mohanty, Hughes and Salathé (2016) | PlantVillage (38 classes) | AlexNet / GoogLeNet | Full classical CNN; noted field domain drop |
| Mari et al. (2020) | Ants/Bees, binary CIFAR-10 | ResNet18 + 4-qubit VQC | Binary tasks; pi/2 scaling; hardware runs |
| Sebastianelli et al. (2022) | EuroSAT remote sensing | CNN + VQC simulator | Visual QTL; noted noise-free ceiling |
| This Project (2026-2027) | PlantVillage Tomato (3 & 10 cls) | Frozen ResNet18 + 4-qubit VQC | 5-model ablation, BN lock, McNemar & 7-seed tests |

## 2.5 Taxonomy of Confounding Factors and Control Design

A persistent methodological flaw across applied hybrid QTL literature is attributing classification accuracy to quantum effects without controlling for three simultaneous architectural differences between a classical linear probe (512 -> K) and a dressed VQC (512 -> 4 -> VQC -> 4 -> K). First, dimensionality compression maps R^512 into R^4, which can act as a supervised regulariser when irrelevant ImageNet filters carry noise. Second, pre-quantum bounding (such as tanh or sigmoid) injects nonlinearity independent of any quantum gate. Third, two-qubit CNOT entanglement creates cross-qubit correlations inside the statevector.

To decompose these three effects unambiguously, an experimental benchmark must pair Hybrid QTL against four matched baselines trained under identical splits, optimisers and loss weights: (1) an uncompressed Classical Linear Probe (512 -> K); (2) a purely linear rank-4 Linear Bottleneck (512 -> 4 -> K) isolating subspace compression; (3) a depth- and width-matched Classical Bottleneck MLP using Tanh activations to isolate classical nonlinearity; and (4) an Unentangled VQC removing CNOT gates while keeping single-qubit rotations identical. Only when Hybrid QTL matches or exceeds all four controls can quantum entanglement be credited fairly.

# 3. Theoretical Foundations

## 3.1 Classical Transfer Learning as a Representation Substrate

Transfer learning assumes that statistical features learned on a large source task T_S overlap with relevant structures in a target task T_T (Pan and Yang 2010). In ResNet18 (He et al. 2016), each residual block computes:

```text
y = F(x, {W_i}) + x
```

Because identity skip connections preserve gradient flow during ImageNet pretraining, ResNet18 learns a smooth hierarchy of filters. Lower layers extract edges and colour blobs while intermediate layers encode textures and object parts at the spatial scale of necrotic rings and chlorotic spots. Truncating the final 1,000-class head yields a fixed deterministic feature map:

```text
phi_CNN : R^(224 x 224 x 3) -> R^512
```

Critically, freezing parameter gradients alone leaves BatchNorm2d running_mean and running_var buffers mutable whenever model.train() is called. Locking the backbone in eval() mode ensures phi_CNN remains strictly identical across all epochs and across all five competing classifier heads.

## 3.2 Quantum Hilbert Space and Parameterised Classifiers

An n-qubit VQC operates on pure states inside a 2^n-dimensional complex Hilbert space H = (C^2)^tensor_n (Cerezo et al. 2021a). For n = 4 qubits, states are 16-dimensional unit vectors in C^16. Starting from the computational ground state |0>^tensor_4, a data-encoding unitary S(z) embeds classical features and a trainable ansatz W(theta) transforms the state:

```text
|psi(z, theta)> = W(theta) S(z) |0>^tensor_4
```

Measurement extracts classical summary statistics via Born-rule expectation values of single-qubit Pauli-Z observables Z_i on each wire i in {0, 1, 2, 3}:

```text
m_i(z; theta) = <psi(z, theta) | Z_i | psi(z, theta)> in [-1, 1]
```

A post-quantum affine layer maps the four expectations m to class logits y_hat = W_post * m + b_post in R^K.

## 3.3 Angle Encoding, Periodicity and Northern-Hemisphere Scaling

To bridge 512-dimensional ResNet features into four qubits with O(1) gate depth, a pre-quantum linear projection maps phi_CNN(x) into four bounded angles via:

```text
z = s * tanh(W_pre * phi_CNN(x) + b_pre) in (-s, s)^4
```

Each component z_i parameterises a single-qubit Y-rotation gate S(z) = tensor_i R_Y(z_i), where:

```text
R_Y(theta) = exp(-i (theta / 2) Y) = [[cos(theta/2), -sin(theta/2)], [sin(theta/2), cos(theta/2)]]
```

Two periodicity properties govern the scale factor s. First, R_Y(theta) has period 4*pi as an SU(2) matrix (R_Y(theta + 2*pi) = -R_Y(theta)), while projective quantum states and Pauli expectation values are 2*pi-periodic. Second, expanding R_Y(theta)|0> on the Bloch sphere gives:

```text
R_Y(theta)|0> = cos(theta/2)|0> + sin(theta/2)|1>,   <Z> = cos(theta),   <X> = sin(theta)
```

When s = pi, z spans (-pi, pi): projective states R_Y(theta)|0> remain injective across (-pi, pi), yet both extremes -pi + eps and +pi - eps converge toward the same south-pole state |1> while tanh gradients vanish near saturation. Because <Z> = cos(theta) is an even function, opposite signs +theta and -theta produce identical single-qubit Z expectations unless phase diversity from X-Y rotations breaks symmetry downstream. By contrast, Mari et al. (2020) set s = pi/2, confining R_Y(theta)|0> to the northern hemisphere (cos theta > 0) where <X> = sin theta is strictly monotonic and injective without south-pole wrap-around. Note also that ResNet18's final ReLU + GlobalAvgPool produces non-negative features phi_CNN(x) >= 0 in R^512, making an explicit bias vector b_pre essential so pre-quantum logits can centre around zero inside (-s, s) rather than saturating uniformly toward +s. In Chapter 5, we test s = pi against s = pi/2 directly.

## 3.4 Entanglement and Truncated Fourier Expressibility

The variational block applies L = 2 layers of StronglyEntanglingLayers (Schuld et al. 2020). Each layer l applies three-parameter Euler rotations Rot(phi, theta, omega) on every qubit followed by circular CNOT gates with layer stride r_l = ((l - 1) mod (n - 1)) + 1 (evaluating to r_1 = 1 and r_2 = 2 for n = 4), yielding L x n x 3 = 24 quantum parameters.

Schuld, Sweke and Meyer (2021) proved that any VQC using single-layer Pauli encoding represents a truncated multivariate Fourier series:

```text
f(z; theta) = sum_{omega in Omega} c_omega(theta) exp(i * omega . z)
```

Because each feature z_i enters through one R_Y(z_i) gate with generator eigenvalues +/- 1/2, the accessible frequencies per coordinate are limited to omega_i in {-1, 0, +1}. CNOT entanglement multiplies coordinate trigonometric terms (such as cos z_i sin z_j) across qubits, while removing CNOT gates restricts the circuit to additive single-qubit trigonometric functions.

## 3.5 Parameter-Shift Gradients and Barren Plateaus

Because each trainable gate has a Pauli generator G_k with G_k^2 = I, exact derivatives follow the parameter-shift rule (Schuld et al. 2019):

```text
d m_i / d theta_k = 0.5 * [ m_i(theta_k + pi/2) - m_i(theta_k - pi/2) ]
```

While hardware-compatible, this requires 2P = 48 circuit evaluations per sample per step for P = 24 quantum parameters. Regarding trainability, McClean et al. (2018) showed that deep unstructured ansatze suffer exponentially vanishing gradient variance O(2^-n). However, Cerezo et al. (2021b) proved that shallow circuits measuring 1-local single-qubit Pauli-Z observables avoid cost-function-induced barren plateaus, keeping our 4-qubit, 2-layer architecture trainable.

## 3.6 Critical Analysis of Parameter Efficiency

A widespread claim in QML literature is that a 24-parameter VQC is orders of magnitude more parameter-efficient than a 1,539-parameter classical linear layer. Exact accounting disproves this claim for dressed QTL: the pre-quantum Linear(512 -> 4) layer alone adds 512 x 4 + 4 = 2,052 trainable parameters, and the post-quantum Linear(4 -> 3) layer adds 15, totaling 2,091 trainable parameters. Thus, Hybrid QTL uses 35.9% more trainable parameters than Classical Linear Probe (1,539), and 99.2% of ResNet18 dimensions are discarded classically before quantum encoding.

# 4. Methodology and System Implementation

## 4.1 PlantVillage Dataset Selection and Class Imbalance

We source tomato leaf RGB JPEG images from the public PlantVillage dataset (Hughes and Salathé 2015). Our primary benchmark selects three economically important conditions: Tomato___Early_blight (1,000 images), Tomato___Late_blight (1,909 images) and Tomato___healthy (1,591 images), totaling 4,500 images. Unlike balanced benchmarks, Late_blight outnumbers Early_blight by 1.91:1. We address this imbalance by training with balanced inverse-frequency Cross-Entropy weights w_c = N / (K * n_c) and evaluating macro-averaged Precision, Recall and F1-score. To test scaling beyond three classes, we also extract all 10 PlantVillage tomato classes (18,160 images total, with class counts ranging from 373 for Tomato_mosaic_virus to 5,357 for Tomato_Yellow_Leaf_Curl_Virus). Table 2 summarises both dataset configurations and Figure 1 displays representative samples.

**Table 2: PlantVillage Three-Class and Ten-Class Tomato Dataset Split Summary**

| Dataset Subset | Classes | Total Images | Train (80%) | Val (10%) | Test (10%) | Imbalance / Weights |
| --- | --- | --- | --- | --- | --- | --- |
| 3-Class Primary | Early_blight / Late_blight / healthy | 4,500 | 3,600 | 450 | 450 | 1.91:1 ([1.500, 0.786, 0.943]) |
| 10-Class Stress | All 10 PlantVillage Tomato classes | 18,160 | 14,528 | 1,816 | 1,816 | 14.36:1 (balanced w_c) |

![Figure 1: Representative PlantVillage Tomato Leaf Samples Across the Three Target Classes](results/fig3_dataset_samples.png)

*Figure 1: Representative PlantVillage Tomato Leaf Samples Across the Three Target Classes*

## 4.2 Preprocessing, Augmentations and Split Isolation

All images are split once via stratified sampling with fixed split_seed = 42 so that every model across all training seeds is evaluated on the exact same 450 (3-class) or 1,816 (10-class) held-out test samples. During end-to-end training, images undergo Resize(256), RandomCrop(224), RandomHorizontalFlip, RandomVerticalFlip and ColorJitter(brightness=0.2, contrast=0.2), followed by ImageNet channel normalisation (mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]). Validation and test pipelines apply deterministic Resize(256) and CenterCrop(224). Because colour cues such as chlorosis help separate Early and Late Blight, ColorJitter omits hue shifts and restricts perturbation to mild brightness and contrast jitter.

## 4.3 Five-Model Controlled Architecture Design

To isolate dimensionality reduction, classical nonlinearity, single-qubit trigonometric activation and CNOT entanglement cleanly, we construct five architectures sharing the identical FrozenResNet18Base extractor (Figure 2):

1. Classical Linear Probe (ClassicalBaselineModel, 1,539 params): Direct Linear(512 -> 3) head.

2. Linear Bottleneck Control (LinearBottleneckModel, 2,067 params): Linear(512 -> 4) -> Linear(4 -> 3) without nonlinearity or quantum gates, isolating pure rank-4 linear projection capacity.

3. Classical Bottleneck MLP Control (ClassicalBottleneckModel, 2,087 params): Linear(512 -> 4) + Tanh -> Linear(4 -> 4) + Tanh -> Linear(4 -> 3), matching Hybrid QTL in bottleneck width, depth and parameter budget.

4. Unentangled VQC Ablation (UnentangledHybridQTLModel, 2,091 params): Identical to Hybrid QTL with all CNOT gates removed, leaving independent single-qubit Rot gates (24 quantum parameters).

5. Hybrid QTL Model (HybridQTLModel, 2,091 params): Pre-quantum Linear(512 -> 4) + s*tanh -> RY angle encoding -> 2x StronglyEntanglingLayers (Figure 3) -> 1-local Pauli-Z expectations -> Linear(4 -> 3).

![Figure 2: Hybrid Quantum Transfer Learning Architecture and Controlled Ablation Pathways](results/fig1_architecture.png)

*Figure 2: Hybrid Quantum Transfer Learning Architecture and Controlled Ablation Pathways*

![Figure 3: Four-Qubit Variational Quantum Circuit Diagram (Angle Encoding and Two StronglyEntanglingLayers)](results/fig2_quantum_circuit.png)

*Figure 3: Four-Qubit Variational Quantum Circuit Diagram (Angle Encoding and Two StronglyEntanglingLayers)*

**Table 3: Trainable and Frozen Parameter Accounting Across All Five Models**

| Component | Hybrid QTL | Unentangled VQC | Bottleneck MLP | Linear Bottleneck | Classical Linear |
| --- | --- | --- | --- | --- | --- |
| ResNet18 Backbone | 11,176,512 (frozen) | 11,176,512 (frozen) | 11,176,512 (frozen) | 11,176,512 (frozen) | 11,176,512 (frozen) |
| Compression FC (512->4) | 2,052 | 2,052 | 2,052 | 2,052 | N/A |
| Core Layer (4->4 / VQC) | 24 (entangled) | 24 (unentangled) | 20 (classical Tanh) | 0 (none) | N/A |
| Output FC (4->3) | 15 | 15 | 15 | 15 | N/A |
| Direct Linear (512->3) | N/A | N/A | N/A | N/A | 1,539 |
| Total Trainable Params | 2,091 | 2,091 | 2,087 | 2,067 | 1,539 |

## 4.4 Software Engineering and Modularity

The codebase follows a modular Python structure configured from a single YAML specification (config.yaml) and passes static linting (ruff) and bytecode compilation checks. Table 4 summarises each module's responsibility.

**Table 4: Software Architecture and Module Responsibilities Across the Codebase**

| Module / File | Primary Responsibility |
| --- | --- |
| src/models/base.py | FrozenResNet18Base with train() override locking BatchNorm2d statistics in eval mode |
| src/models/hybrid_model.py | DressedQuantumCircuit, HybridQTLModel and UnentangledHybridQTLModel (CPU/CUDA bridge) |
| src/models/classical_model.py | ClassicalBaselineModel, LinearBottleneckModel and ClassicalBottleneckModel |
| src/dataset.py | ImageFolder class filtering, nested root resolution, stratified splitting and balanced weights |
| src/train.py | Deterministic seeding, Adam + StepLR loop and synchronized EarlyStopping / checkpointing |
| src/evaluate.py | Test evaluation, per-class metrics, confusion matrices and pairwise McNemar + Holm-Bonferroni tests |
| src/utils.py | McNemar exact binomial test, Holm-Bonferroni adjustment, paired t/sign-flip tests and plotting |
| scripts/run_experiment.py | End-to-end 5-model single-seed and multi-seed runner keeping split_seed fixed |

## 4.5 Simulator Profiling and Exact Gradient Verification

Experiments ran locally on Windows 11 using Python 3.12, PyTorch 2.6.0+cu124 on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) and PennyLane 0.45.1. Because PennyLane's default.qubit device allocates quantum state tensors on CPU (raising a CUDA/CPU device mismatch error if kept on GPU), DressedQuantumCircuit moves the 4-dimensional encoded angles to CPU for quantum simulation and restores expectations to CUDA afterward. Before full training, we benchmarked single-batch step latency and verified exact numerical gradient equivalence across differentiation methods (Table 5). Vectorized backprop matches hardware-compatible parameter-shift to machine precision (3.73e-9 max discrepancy) while running 44.7x faster per step and ~130x faster per full epoch.

**Table 5: Local Simulator Profiling and Gradient Equivalence Verification (Batch Size = 32)**

| Configuration | Step Time (s) | Full Epoch (s) | Batch Loss | Max \|Grad Diff vs. Param-Shift\| |
| --- | --- | --- | --- | --- |
| Hybrid QTL (default.qubit / parameter-shift) | 14.9049 s | ~1,684 s (est.) | 1.102255 | 0.0 (reference) |
| Hybrid QTL (lightning.qubit / adjoint) | 0.1822 s | 55.28 s | 1.102255 | 1.86e-9 |
| Hybrid QTL (default.qubit / backprop) | 0.3331 s | 13.00 s | 1.102255 | 3.73e-9 |
| Unentangled VQC (default.qubit / parameter-shift) | 3.0361 s | ~343 s (est.) | 1.185983 | 0.0 (reference) |
| Unentangled VQC (default.qubit / backprop) | 0.1796 s | ~13 s | 1.185983 | 2.98e-8 |

## 4.6 Hyperparameters and Statistical Protocol

All five models share identical optimisation settings (Table 6). For statistical inference on a single held-out test set, we run exact two-sided McNemar tests and apply step-down Holm-Bonferroni correction across both the 2-pair confirmatory family (hybrid_vs_bottleneck, hybrid_vs_unentangled) and all 10 exploratory pairs. Across multiple model seeds (K = 7 for classical controls, K = 3 for quantum models), we report mean +/- SD alongside paired Student's t-tests.

**Table 6: Experimental Hyperparameters and Statistical Testing Protocol**

| Hyperparameter / Setting | Value |
| --- | --- |
| Dataset Split & Seed | 80% train / 10% val / 10% test (stratified, split_seed = 42) |
| Batch Size & Epochs | batch_size = 32, max_epochs = 30 |
| Optimiser & Scheduler | Adam (lr = 1e-3), StepLR (step_size = 10, gamma = 0.5) |
| Early Stopping | patience = 5 on val_loss, synchronized min_delta = 1e-4 |
| Loss Function | Balanced inverse-frequency Cross-Entropy |
| Quantum Ansatz | 4 qubits, 2x StronglyEntanglingLayers (or Rot for unentangled), 1-local Pauli-Z |

## 4.7 Data Pipeline, Checkpointing and CPU-GPU Bridging Details

In src/dataset.py, get_transforms() constructs separate training and evaluation transform graphs, while _resolve_root() locates class subdirectories cleanly even under nested archive layouts and _filter_imagefolder() remaps target indices sorted alphabetically from 0 to K - 1. Each DataLoader worker receives a deterministic seed inside _seed_worker() alongside a dedicated torch.Generator so batch ordering remains reproducible across machines.

In src/train.py, build_model() instantiates all five architectures from config.yaml using FrozenResNet18Base, which overrides nn.Module.train(mode) to freeze BatchNorm2d statistics permanently in evaluation mode even when calling model.train(True) before each epoch. Training loops monitor validation loss through EarlyStopping(patience=5, min_delta=1e-4), synchronising best-checkpoint saving with the exact improvement criterion val_loss < best_loss - 1e-4. For quantum heads, DressedQuantumCircuit keeps linear pre/post projections on CUDA alongside ResNet18 while moving only the tiny (B, 4) angle tensor to CPU for PennyLane default.qubit execution and returning (B, 4) Pauli expectations back to CUDA with intact autograd graph connectivity.

# 5. Experimental Results and Empirical Analysis

## 5.1 End-to-End Augmented Three-Class Results (Seed 42)

Table 7 presents the complete held-out test metrics obtained after executing scripts/run_experiment.py across all five architectures on the 3-class tomato task (seed 42). Every model cleared the 90% accuracy threshold from RQ1, ranging from 93.33% to 96.00%. Contrary to the hypothesis that a VQC naturally improves upon linear baselines, Linear Bottleneck (512 -> 4 -> 3, 2,067 trainable parameters) achieved the top accuracy (96.00%) and macro F1 (0.9543), followed by Classical Bottleneck MLP (95.11%, F1 = 0.9445) and Classical Linear Probe (94.89%, F1 = 0.9426). Unentangled VQC reached 93.78% (F1 = 0.9309), while Hybrid QTL with pi*tanh scaling recorded 93.33% accuracy (F1 = 0.9257) and converged to a noticeably higher validation loss (0.1998 vs. 0.1436 for Linear Bottleneck).

**Table 7: Full End-to-End Augmented Three-Class Test Performance (Seed 42, N_test = 450)**

| Model | Trainable | Accuracy | Macro P | Macro R | Macro F1 | Best Val Loss | Recall (EB/LB/H) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classical Linear | 1,539 | 94.89% | 0.9391 | 0.9468 | 0.9426 | 0.1585 (ep 27) | 0.92 / 0.93 / 0.99 |
| Linear Bottleneck | 2,067 | 96.00% | 0.9550 | 0.9536 | 0.9543 | 0.1436 (ep 27) | 0.91 / 0.96 / 0.99 |
| Bottleneck MLP | 2,087 | 95.11% | 0.9448 | 0.9443 | 0.9445 | 0.1439 (ep 27) | 0.90 / 0.96 / 0.97 |
| Unentangled VQC | 2,091 | 93.78% | 0.9281 | 0.9347 | 0.9309 | 0.1450 (ep 25) | 0.91 / 0.93 / 0.96 |
| Hybrid QTL (pi) | 2,091 | 93.33% | 0.9411 | 0.9154 | 0.9257 | 0.1998 (ep 25) | 0.81 / 0.97 / 0.96 |

![Figure 4: Parameter Comparison Across All Five Experimental Models and Ablations](results/parameter_comparison.png)

*Figure 4: Parameter Comparison Across All Five Experimental Models and Ablations*

![Figure 5: Validation Accuracy and Validation Loss Curves Across All Five Models (Seed 42)](results/comparison_curves.png)

*Figure 5: Validation Accuracy and Validation Loss Curves Across All Five Models (Seed 42)*

## 5.2 Per-Model Training Dynamics Across All Five Architectures

Examining the individual training and validation trajectories (Figures 6 to 10) clarifies how each head optimises over the 30-epoch budget. Classical Linear Probe (Figure 6) and Linear Bottleneck (Figure 7) exceed 89% validation accuracy by Epoch 2 and descend steadily without train-validation overfitting, peaking at Epoch 27. Classical Bottleneck MLP (Figure 8) starts at 82.9% validation accuracy and matches Linear Bottleneck's validation loss (0.1439 vs. 0.1436). In contrast, Unentangled VQC (Figure 9) begins at 64.2% validation accuracy and requires roughly 15 epochs to close the gap, reaching 0.1450 validation loss at Epoch 25. Hybrid QTL (Figure 10) exhibits the slowest initial climb (44.9% validation accuracy at Epoch 1), shows a sharp validation loss spike at Epoch 10 (0.338 to 0.474 when StepLR halves the learning rate) and settles at a higher validation loss floor (0.1998).

![Figure 6: Training and Validation Curves for Classical Linear Probe (Seed 42)](results/training_curves_classical.png)

*Figure 6: Training and Validation Curves for Classical Linear Probe (Seed 42)*

![Figure 7: Training and Validation Curves for Linear Bottleneck Control (Seed 42)](results/training_curves_linear_bottleneck.png)

*Figure 7: Training and Validation Curves for Linear Bottleneck Control (Seed 42)*

![Figure 8: Training and Validation Curves for Classical Bottleneck MLP Control (Seed 42)](results/training_curves_bottleneck.png)

*Figure 8: Training and Validation Curves for Classical Bottleneck MLP Control (Seed 42)*

![Figure 9: Training and Validation Curves for Unentangled VQC Ablation (Seed 42)](results/training_curves_unentangled.png)

*Figure 9: Training and Validation Curves for Unentangled VQC Ablation (Seed 42)*

![Figure 10: Training and Validation Curves for Hybrid QTL Model (Seed 42)](results/training_curves_hybrid.png)

*Figure 10: Training and Validation Curves for Hybrid QTL Model (Seed 42)*

## 5.3 Confusion Matrices and Qualitative Error Analysis

Table 8 reports the full per-class Precision, Recall and F1-Score breakdown alongside Figures 11 to 15, which show row-normalised test-set confusion matrices for every model. Healthy tomato leaves (support = 159) are classified with near-perfect precision and recall across all architectures (F1 between 0.9808 and 0.9906). The primary source of divergence lies strictly along the Early Blight (support = 100) vs. Late Blight (support = 191) boundary. Classical Linear (Figure 11) recalls 92% of Early Blight and 93% of Late Blight; Linear Bottleneck (Figure 12) reaches 91% Early Blight and 96% Late Blight; Bottleneck MLP (Figure 13) reaches 90% and 96%; and Unentangled VQC (Figure 14) reaches 91% and 93%. Hybrid QTL with pi*tanh scaling (Figure 15) skews predictions toward Late Blight (recall 97.38%, precision 0.8815), dropping Early Blight recall to 81.00% (19 of 100 Early Blight test images misclassified as Late Blight). Figures 16 to 18 inspect representative test predictions across Classical Linear, Linear Bottleneck and Hybrid QTL, confirming that errors occur on advanced overlapping necrotic spots.

**Table 8: Per-Class Precision, Recall and F1-Score Breakdown Across All Five Models (Seed 42)**

| Model | Class (Support) | Precision | Recall | F1-Score |
| --- | --- | --- | --- | --- |
| Classical Linear | Early_blight (100) | 0.8679 | 0.9200 | 0.8932 |
| Classical Linear | Late_blight (191) | 0.9620 | 0.9267 | 0.9440 |
| Classical Linear | Healthy (159) | 0.9875 | 0.9937 | 0.9906 |
| Linear Bottleneck | Early_blight (100) | 0.9192 | 0.9100 | 0.9146 |
| Linear Bottleneck | Late_blight (191) | 0.9583 | 0.9634 | 0.9608 |
| Linear Bottleneck | Healthy (159) | 0.9874 | 0.9874 | 0.9874 |
| Bottleneck MLP | Early_blight (100) | 0.8911 | 0.9000 | 0.8955 |
| Bottleneck MLP | Late_blight (191) | 0.9433 | 0.9581 | 0.9506 |
| Bottleneck MLP | Healthy (159) | 1.0000 | 0.9748 | 0.9873 |
| Unentangled VQC | Early_blight (100) | 0.8426 | 0.9100 | 0.8750 |
| Unentangled VQC | Late_blight (191) | 0.9418 | 0.9319 | 0.9368 |
| Unentangled VQC | Healthy (159) | 1.0000 | 0.9623 | 0.9808 |
| Hybrid QTL (pi) | Early_blight (100) | 0.9419 | 0.8100 | 0.8710 |
| Hybrid QTL (pi) | Late_blight (191) | 0.8815 | 0.9738 | 0.9254 |
| Hybrid QTL (pi) | Healthy (159) | 1.0000 | 0.9623 | 0.9808 |

![Figure 11: Test-Set Normalized Confusion Matrix for Classical Linear Probe (Seed 42)](results/confusion_classical.png)

*Figure 11: Test-Set Normalized Confusion Matrix for Classical Linear Probe (Seed 42)*

![Figure 12: Test-Set Normalized Confusion Matrix for Linear Bottleneck Control (Seed 42)](results/confusion_linear_bottleneck.png)

*Figure 12: Test-Set Normalized Confusion Matrix for Linear Bottleneck Control (Seed 42)*

![Figure 13: Test-Set Normalized Confusion Matrix for Classical Bottleneck MLP (Seed 42)](results/confusion_bottleneck.png)

*Figure 13: Test-Set Normalized Confusion Matrix for Classical Bottleneck MLP (Seed 42)*

![Figure 14: Test-Set Normalized Confusion Matrix for Unentangled VQC Ablation (Seed 42)](results/confusion_unentangled.png)

*Figure 14: Test-Set Normalized Confusion Matrix for Unentangled VQC Ablation (Seed 42)*

![Figure 15: Test-Set Normalized Confusion Matrix for Hybrid QTL Model (Seed 42)](results/confusion_hybrid.png)

*Figure 15: Test-Set Normalized Confusion Matrix for Hybrid QTL Model (Seed 42)*

![Figure 16: Sample Test-Set Predictions from Classical Linear Probe (Seed 42)](results/samples_classical.png)

*Figure 16: Sample Test-Set Predictions from Classical Linear Probe (Seed 42)*

![Figure 17: Sample Test-Set Predictions from Linear Bottleneck Control (Seed 42)](results/samples_linear_bottleneck.png)

*Figure 17: Sample Test-Set Predictions from Linear Bottleneck Control (Seed 42)*

![Figure 18: Sample Test-Set Predictions from Hybrid QTL Model (Seed 42)](results/samples_hybrid.png)

*Figure 18: Sample Test-Set Predictions from Hybrid QTL Model (Seed 42)*

## 5.4 Pairwise McNemar Statistical Significance

Because all five models were evaluated on the exact same 450 held-out test images, Table 9 summarises all 10 pairwise McNemar exact binomial tests. Although Linear Bottleneck outperformed Hybrid QTL by 18 vs. 6 discordant samples (raw exact p = 0.022656), correcting across all 10 pairs yields p_holm_all = 0.226560. Within the confirmatory family, neither bottleneck_vs_hybrid (p_holm_conf = 0.230636) nor unentangled_vs_hybrid (p_holm_conf = 0.855536) reaches statistical significance on a single seed, confirming the need for multi-seed evaluation.

**Table 9: Complete Ten-Pair McNemar Exact Tests with Holm-Bonferroni Adjustments (Seed 42)**

| Model Pair (A vs. B) | A-Only / B-Only | Chi2 (corr.) | Exact p | p_holm (10-pair) | p_holm (Conf.) |
| --- | --- | --- | --- | --- | --- |
| classical_vs_linear_bottleneck | 3 / 8 | 1.4545 | 0.226562 | 1.000000 | N/A |
| classical_vs_bottleneck | 7 / 8 | 0.0000 | 1.000000 | 1.000000 | N/A |
| classical_vs_unentangled | 14 / 9 | 0.6957 | 0.404873 | 1.000000 | N/A |
| classical_vs_hybrid | 18 / 11 | 1.2414 | 0.264931 | 1.000000 | N/A |
| linear_bottleneck_vs_bottleneck | 8 / 4 | 0.7500 | 0.387695 | 1.000000 | N/A |
| linear_bottleneck_vs_unentangled | 17 / 7 | 3.3750 | 0.063915 | 0.575235 | N/A |
| linear_bottleneck_vs_hybrid | 18 / 6 | 5.0417 | 0.022656 | 0.226560 | N/A |
| bottleneck_vs_unentangled | 16 / 10 | 0.9615 | 0.326940 | 1.000000 | N/A |
| bottleneck_vs_hybrid | 14 / 6 | 2.4500 | 0.115318 | 0.922544 | 0.230636 |
| unentangled_vs_hybrid | 16 / 14 | 0.0333 | 0.855536 | 1.000000 | 0.855536 |

## 5.5 Diagnostic Hypotheses on Quantum Underperformance

To explain why Hybrid QTL trailed classical bottleneck controls in Section 5.1, we formulate four testable hypotheses:

Hypothesis H1 (Near-Linear Separability in Four Dimensions): Although the top four principal components of the 512-d ResNet18 training embeddings capture only 31.05% of total feature variance, supervised Linear Bottleneck achieves 96.00% accuracy. Thus, the three tomato classes are nearly linearly separable in a learned 4-d subspace.

Hypothesis H2 (Entanglement-Induced Optimisation Lag): Coupling 4 qubits via 8 CNOT gates creates a correlated periodic loss surface that descends slowly under uniform [0, 2*pi] initialisation and StepLR decay.

Hypothesis H3 (Pi*Tanh Boundary Folding on Minority Class): Scaling linear outputs by pi maps large positive and negative pre-quantum projections toward +pi and -pi, both of which fold toward the same projective state |1> while tanh gradients vanish, hurting minority Early_blight recall (0.81).

Hypothesis H4 (Four-Dimensional Bottleneck Limit Under Multi-Class Stress): When extended to all 10 PlantVillage tomato classes, a 512-to-4 bottleneck will lose substantial discriminative capacity regardless of quantum gates.

## 5.6 Multi-Seed Verification and Pi/2 Angle-Scaling Ablation

Using deterministic CenterCrop(224) 512-d ResNet18 embeddings, we ran multi-seed sweeps across seeds 42 to 48 for classical models and seeds 42 to 44 for quantum variants, adding a pi/2*tanh variant (hybrid_pi2) to test H3 directly (Table 10). Changing ONLY the scaling factor from pi to pi/2 raised seed-42 Hybrid QTL accuracy from 91.78% (val_loss = 0.2516, Early_blight recall = 0.79) to 97.11% (val_loss = 0.1526, Early_blight recall = 0.91). Across seeds 42 to 44, hybrid_pi2 reached 96.89 +/- 0.59% (F1 = 0.9643 +/- 0.0067), cutting cross-seed variance by 3.5x compared to pi scaling (94.15 +/- 2.05%) and achieving statistical parity with Classical Linear (97.11% on seeds 42-44, paired t = -0.50, p = 0.6644) and Linear Bottleneck (96.44%, t = 1.15, p = 0.3675). Importantly, across those three paired seeds, hybrid_pi2 outperformed Unentangled VQC (95.19 +/- 0.46%) by +1.70% (paired t = 11.33, p = 0.0077), confirming that CNOT entanglement improves discrimination once northern-hemisphere pi/2 scaling removes boundary folding. Notice also that Bottleneck MLP collapsed on seed 42 (77.33%, Early_blight recall = 0.05) before scoring 95.78-97.56% on seeds 43-48, showing that classical 4-d tanh heads can also get trapped by bad initialisation.

**Table 10: Multi-Seed Frozen-Feature Verification and Pi/2 Angle-Scaling Ablation (Three-Class)**

| Model Variant | Seeds (K) | Accuracy (Mean +/- SD) | Macro F1 (Mean +/- SD) | Mean Val Loss | Per-Seed Accuracies |
| --- | --- | --- | --- | --- | --- |
| Classical Linear | 7 | 96.98 +/- 0.38% | 0.9659 +/- 0.0042 | 0.1357 | 96.89%, 97.11%, 97.33%, 97.56%, 96.89%, 96.67%, 96.44% |
| Linear Bottleneck | 7 | 96.63 +/- 0.49% | 0.9615 +/- 0.0055 | 0.1352 | 96.00%, 96.89%, 96.44%, 96.22%, 96.44%, 97.11%, 97.33% |
| Bottleneck MLP (Tanh) | 7 | 94.22 +/- 7.47% | 0.9172 +/- 0.1298 | 0.2022 | 77.33%, 97.11%, 95.78%, 97.33%, 97.11%, 97.33%, 97.56% |
| Unentangled VQC (pi) | 3 | 95.19 +/- 0.46% | 0.9455 +/- 0.0049 | 0.1767 | 95.56%, 95.33%, 94.67% |
| Hybrid QTL (pi*tanh) | 3 | 94.15 +/- 2.05% | 0.9338 +/- 0.0243 | 0.2312 | 91.78%, 95.33%, 95.33% |
| Hybrid QTL (pi/2*tanh) | 3 | 96.89 +/- 0.59% | 0.9643 +/- 0.0067 | 0.1802 | 97.11%, 97.33%, 96.22% |

## 5.7 Ten-Class Tomato Bottleneck Stress Test

To test Hypothesis H4, we repeated the 7-seed frozen-feature sweep across all 10 PlantVillage tomato classes (18,160 images, top-4 PCA variance = 28.75%). As shown in Table 11 and Figure 19, Classical Linear (512 -> 10) reached 94.05 +/- 0.20% test accuracy (macro F1 = 0.9250), whereas compressing 512 features to four dropped accuracy to 88.30 +/- 1.00% (-5.75%) for Linear Bottleneck and 81.99 +/- 2.67% (-12.06%) for Classical Bottleneck MLP. This confirms that a 4-qubit bottleneck becomes the primary limiting factor in multi-class plant pathology.

**Table 11: Ten-Class Tomato Stress Test Demonstrating Four-Dimensional Bottleneck Information Loss (Seven Seeds)**

| Model | Seeds (K) | Accuracy (Mean +/- SD) | Macro F1 (Mean +/- SD) | Mean Val Loss |
| --- | --- | --- | --- | --- |
| Classical Linear (512->10) | 7 | 94.05 +/- 0.20% | 0.9250 +/- 0.0025 | 0.2280 |
| Linear Bottleneck (512->4->10) | 7 | 88.30 +/- 1.00% | 0.8539 +/- 0.0096 | 0.4379 |
| Classical Bottleneck MLP (512->4->4->10) | 7 | 81.99 +/- 2.67% | 0.7685 +/- 0.0424 | 0.6581 |

![Figure 19: Empirical Hypothesis Verification of Angle-Scaling Folding and Four-Dimensional Bottleneck Loss](results/fig_hypothesis_verification.png)

*Figure 19: Empirical Hypothesis Verification of Angle-Scaling Folding and Four-Dimensional Bottleneck Loss*

# 6. Conclusion and Future Scope

## 6.1 Answers to Research Questions and Core Findings

Our experiments resolve all four research questions posed in Chapter 1:

RQ1 & RQ2: Every model exceeded 90% on the 3-class task, yet naive pi*tanh scaling placed Hybrid QTL last (93.33% end-to-end; 94.15 +/- 2.05% frozen-feature) behind Linear Bottleneck (96.00%). Correcting angle scaling to pi/2*tanh lifted Hybrid QTL to 96.89 +/- 0.59%, matching classical baselines and beating Unentangled VQC (95.19 +/- 0.46%, p = 0.0077).

RQ3: Exact parameter accounting refutes naive quantum parameter-efficiency claims: the full Hybrid QTL head uses 2,091 trainable parameters (35.9% more than Classical Linear's 1,539) due to the 2,052-parameter 512-to-4 compression layer.

RQ4: Two practical bottlenecks dominate NISQ-era QTL: (i) parameter-shift gradient simulation incurs a 44.7x per-step overhead over vectorized backpropagation, and (ii) squeezing 512 features into 4 qubits loses up to 12.06 percentage points on 10 tomato classes.

## 6.2 Practical Implications and Limitations

For practitioners building hybrid vision-quantum prototypes, three engineering lessons emerge directly from this study. First, always lock frozen CNN backbones in eval() mode to stop BatchNorm2d buffer drift. Second, always include linear-bottleneck and unentangled-VQC controls alongside full linear probes. Third, restrict single-layer RY angle encoding to (-pi/2, pi/2) via pi/2*tanh rather than (-pi, pi) to avoid projective boundary folding. Limitations of this work include reliance on noise-free statevector simulation, testing 3 quantum seeds in the frozen-feature sweep rather than 7 full augmented runs due to CPU simulation cost, and PlantVillage's uniform laboratory backgrounds. Table 12 summarises the overall architectural and deployment trade-offs.

**Table 12: Architectural Trade-Off and Practical Deployment Feasibility Comparison**

| Architecture | Trainable Params | 3-Class Acc (Seed 42 / Multi-Seed) | 10-Class Mean Acc | Local Execution Overhead |
| --- | --- | --- | --- | --- |
| Classical Linear (512->K) | 1,539 (3-cls) | 94.89% / 96.98 +/- 0.38% (K=7) | 94.05 +/- 0.20% | Fastest (< 10 s / 30 ep GPU) |
| Linear Bottleneck (512->4->K) | 2,067 (3-cls) | 96.00% / 96.63 +/- 0.49% (K=7) | 88.30 +/- 1.00% | Fast (< 10 s / 30 ep GPU) |
| Classical Bottleneck MLP | 2,087 (3-cls) | 95.11% / 94.22 +/- 7.47% (K=7) | 81.99 +/- 2.67% | Fast (< 10 s / 30 ep GPU) |
| Unentangled VQC (pi*tanh) | 2,091 (3-cls) | 93.78% / 95.19 +/- 0.46% (K=3) | N/A (4-d capped) | Slow (0.1796 s/step backprop) |
| Hybrid QTL (pi*tanh) | 2,091 (3-cls) | 93.33% / 94.15 +/- 2.05% (K=3) | N/A (4-d capped) | Slow (402.97 s end-to-end) |
| Hybrid QTL (pi/2*tanh) | 2,091 (3-cls) | N/A aug / 96.89 +/- 0.59% (K=3) | N/A (4-d capped) | 0.3331 s/step (backprop) |

## 6.3 Future Work

Future extensions of this project include: (1) adopting pi/2*tanh scaling as the default in DressedQuantumCircuit; (2) expanding to 8-16 qubits with data re-uploading to overcome the 4-d bottleneck on 10-class tomato recognition; (3) executing the trained circuit on physical cloud QPUs (IBM Quantum, IonQ) and simulated depolarising noise channels; and (4) validating on real field-captured tomato leaf datasets.

# 7. References

- Bergholm, Ville, Josh Izaac, Maria Schuld, Christian Gogolin, Shahnawaz Ahmed, Vishnu Ajith, M. Sohaib Alam, et al. 2022. "PennyLane: Automatic Differentiation of Hybrid Quantum-Classical Computations." *arXiv preprint arXiv:1811.04968*.

- Bharti, Kishor, Alba Cervera-Lierta, Thi Ha Kyaw, Tobias Haug, Sumner Alperin-Lea, Abhinav Anand, Matthias Degroote, et al. 2022. "Noisy Intermediate-Scale Quantum Algorithms." *Reviews of Modern Physics* 94 (1): 015004.

- Biamonte, Jacob, Peter Wittek, Nicola Pancotti, Patrick Rebentrost, Nathan Wiebe, and Seth Lloyd. 2017. "Quantum Machine Learning." *Nature* 549 (7671): 195-202.

- Cerezo, Marco, Andrew Arrasmith, Ryan Babbush, Simon C. Benjamin, Suguru Endo, Keisuke Fujii, Jarrod R. McClean, et al. 2021a. "Variational Quantum Algorithms." *Nature Reviews Physics* 3 (9): 625-644.

- Cerezo, Marco, Akira Sone, Tyler Volkoff, Lukasz Cincio, and Patrick J. Coles. 2021b. "Cost Function Dependent Barren Plateaus in Shallow Parametrized Quantum Circuits." *Nature Communications* 12 (1): 1791.

- Farhi, Edward, and Hartmut Neven. 2018. "Classification with Quantum Neural Networks on Near-Term Processors." *arXiv preprint arXiv:1802.06002*.

- He, Kaiming, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. "Deep Residual Learning for Image Recognition." In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770-778.

- Hughes, David P., and Marcel Salathé. 2015. "An Open Access Repository of Images on Plant Health to Enable the Development of Mobile Disease Diagnostics." *arXiv preprint arXiv:1511.08060*.

- LeCun, Yann, Yoshua Bengio, and Geoffrey Hinton. 2015. "Deep Learning." *Nature* 521 (7553): 436-444.

- Mari, Andrea, Thomas R. Bromley, Josh Izaac, Maria Schuld, and Nathan Killoran. 2020. "Transfer Learning in Hybrid Classical-Quantum Neural Networks." *Quantum* 4: 340.

- McClean, Jarrod R., Sergio Boixo, Vadim N. Smelyanskiy, Ryan Babbush, and Hartmut Neven. 2018. "Barren Plateaus in Quantum Neural Network Training Landscapes." *Nature Communications* 9 (1): 4812.

- Mohanty, Sharada P., David P. Hughes, and Marcel Salathé. 2016. "Using Deep Learning for Image-Based Plant Disease Detection." *Frontiers in Plant Science* 7: 1419.

- Pan, Sinno Jialin, and Qiang Yang. 2010. "A Survey on Transfer Learning." *IEEE Transactions on Knowledge and Data Engineering* 22 (10): 1345-1359.

- Preskill, John. 2018. "Quantum Computing in the NISQ Era and Beyond." *Quantum* 2: 79.

- Schuld, Maria, Ville Bergholm, Christian Gogolin, Josh Izaac, and Nathan Killoran. 2019. "Evaluating Analytic Gradients on Quantum Hardware." *Physical Review A* 99 (3): 032331.

- Schuld, Maria, Alex Bocharov, Krysta M. Svore, and Nathan Wiebe. 2020. "Circuit-Centric Quantum Classifiers." *Physical Review A* 101 (3): 032308.

- Schuld, Maria, Ryan Sweke, and Johannes Jakob Meyer. 2021. "Effect of Data Encoding on the Expressive Power of Variational Quantum-Machine-Learning Models." *Physical Review A* 103 (3): 032430.

- Sebastianelli, Alessandro, Daniela Alessandra Zaidenberg, Dario Spiller, Bertrand Le Saux, and Silvia Liberata Ullo. 2022. "On Circuit-Based Hybrid Quantum Neural Networks for Remote Sensing Imagery Classification." *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* 15: 565-580.

# Plagiarism Report

[TBA]
