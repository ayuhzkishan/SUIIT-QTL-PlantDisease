# Quantum Grafts on Classical Roots: Theoretical Foundations of Hybrid Transfer Learning for Agricultural Disease Detection

**SUIIT, Sambalpur University — Seminar Research Paper**
**September 2026**

---

## Abstract

This chapter examines the theoretical foundations of hybrid quantum-classical transfer learning as applied to plant leaf disease classification. Drawing on a research study that grafts a four-qubit variational quantum circuit onto a frozen ResNet18 convolutional backbone, the chapter traces the intellectual lineage from classical transfer learning and convolutional feature extraction through to variational quantum algorithms and the parameter-shift gradient rule. It situates the hybrid approach within the broader discourse on NISQ-era feasibility, discusses the theoretical basis for parameter efficiency in variational quantum circuits, and critically analyses the assumptions and limitations that constrain any near-term quantum machine learning system operating on simulated hardware. The central argument is that the hybrid quantum transfer learning paradigm is best understood not as a replacement for classical deep learning but as a conceptual probe: a methodologically sound vehicle for asking whether quantum degrees of freedom add discriminative capacity when appended to rich classical representations.

---

## 1. Introduction

The intersection of quantum computing and machine learning has attracted substantial theoretical attention since Biamonte et al. (2017) mapped key learning tasks onto quantum information-theoretic primitives and argued that quantum processors might offer asymptotic advantages in certain high-dimensional classification problems. That early optimism has since been tempered by the realities of the noisy intermediate-scale quantum (NISQ) era: physical qubits decohere rapidly, gate error rates remain non-trivial, and the number of reliable qubits available on current hardware is far smaller than the thousands required to demonstrate provable quantum advantage over classical methods (Preskill, 2018).

Plant disease detection represents a concrete and economically significant application domain in which these tensions come to the foreground. Agricultural diseases account for an estimated 20 to 40 per cent of global crop yield loss annually, and early visual identification of foliar symptoms remains one of the most tractable intervention points (Hughes & Salathé, 2015). Classical convolutional neural networks, particularly those based on deep residual architectures, have achieved near-clinical accuracy on curated image benchmarks for this task (Mohanty et al., 2016; He et al., 2016). The question motivating this chapter is whether a variational quantum circuit, operating within the severe parameter constraints of NISQ simulation, can contribute meaningful discriminative capacity when appended to such a classical feature extractor.

This chapter does not evaluate that question empirically. Instead, it constructs the theoretical scaffold within which such a question can be rigorously posed: the transfer learning paradigm that motivates freezing classical weights, the variational quantum algorithm framework that defines what a quantum classifier can and cannot represent, the angle encoding and entanglement strategies that determine how classical features enter quantum Hilbert space, and the fundamental trainability concerns that shadow all near-term quantum learning systems. The chapter concludes by discussing what the hybrid architecture can reveal about the boundary between classical and quantum expressibility, even when run entirely on a classical simulator.

---

## 2. Classical Transfer Learning as a Theoretical Substrate

Transfer learning addresses a fundamental tension in machine learning: learning a task from scratch requires large amounts of labelled data, yet labelled data is precisely the scarce resource in most real-world settings. The theoretical justification for transfer learning rests on the hypothesis that the distribution of features relevant to a source task partially overlaps with the distribution relevant to a target task, and that a representation learned on the source can therefore be reused rather than relearned (Pan & Yang, 2010). The degree to which this hypothesis holds depends on domain proximity — how similar the statistical structure of source and target inputs is — and on the depth at which features become task-specific.

In the case of convolutional neural networks trained on ImageNet, the domain proximity hypothesis has an unusually strong empirical foundation. He et al. (2016) demonstrated that the ResNet architecture, by introducing residual connections that allow gradients to propagate cleanly through hundreds of layers, learns a hierarchy of representations that generalises far beyond the 1,000 classes on which it was trained. Low layers encode orientation edges, colour blobs and texture patches that are domain-agnostic. Intermediate layers encode object parts. Only the final classification layers are task-specific. Freezing the backbone and replacing only the final classifier is therefore a theoretically principled strategy rather than an engineering convenience.

For plant disease classification, the target domain consists of RGB images of leaf surfaces under varying lighting conditions and disease severities. The relevant visual discriminators — necrotic spot patterns, chlorotic halos and mycelial growth textures — are at precisely the spatial scale that ResNet's intermediate layers encode. The pre-trained backbone provides a 512-dimensional embedding of each input image that already captures the perceptually relevant structure, before any quantum processing begins. The theoretical importance of this point is that the quantum circuit in a hybrid QTL system is not expected to learn to see; it is expected to learn to classify representations that are already informative.

---

## 3. Variational Quantum Circuits as Parameterised Classifiers

A variational quantum circuit (VQC) is a quantum circuit whose gates depend on a set of classical parameters optimised by a classical routine. In this sense, a VQC is formally analogous to a parameterised neural network layer: it defines a family of functions indexed by its parameters, and training amounts to finding parameter values that minimise a loss function evaluated on training data. The analogy is useful but imprecise, and understanding where it breaks down is essential for any theoretical account of hybrid learning.

The key structural difference is that a VQC operates on quantum states: vectors in a complex Hilbert space of dimension 2ⁿ, where *n* is the number of qubits. For *n* = 4, this is a 16-dimensional complex vector space, and the circuit acts as a unitary transformation of this space. Classical data enters through an encoding step that maps real-valued features to gate parameters; measurement then extracts classical information from the resulting quantum state. The information available at measurement is constrained by the Born rule: each outcome is a sample from a probability distribution determined by the quantum state, and expectation values of observables such as the Pauli-Z operator are the natural summary statistics.

Schuld et al. (2019) showed that expectation values of Pauli operators with respect to parameterised states can be differentiated exactly using only two evaluations of the circuit at shifted parameter values — the parameter-shift rule. This is significant because it means gradients of a VQC-based loss are hardware-compatible: they can be estimated on real quantum hardware without requiring full statevector access, using a finite-difference-like rule that is exact rather than approximate. For NISQ simulation on a classical computer, the parameter-shift rule comes at a cost of 2P circuit evaluations per gradient step, where P is the total parameter count.

### 3.1 Angle Encoding and Tanh Scaling

The interface between the classical and quantum portions of the hybrid architecture is the angle encoding layer. Classical features — specifically the output of a linear compression from 512 to 4 dimensions passed through a tanh activation — are mapped to rotation angles for RY gates applied to individual qubits. The choice of angle encoding over amplitude encoding or basis encoding reflects a deliberate trade-off: amplitude encoding can represent exponentially many features in a compact quantum state but requires circuits whose depth grows with the number of features, making it impractical on NISQ hardware. Angle encoding is shallow and hardware-compatible, at the cost of using one qubit per feature.

The tanh activation before encoding serves a precise theoretical function. RY gate angles are periodic with period 2π, so inputs must be bounded in the interval (−π, π) to avoid ambiguity. Tanh maps any real-valued input to the open interval (−1, 1); scaling by π produces values in (−π, π). This ensures that the full dynamic range of the rotation is available to the optimiser without wraparound discontinuities. The pre-quantum linear layer simultaneously learns which linear combination of classical features is most informative for the quantum circuit to receive.

### 3.2 Entanglement and Expressive Power

The StronglyEntanglingLayers ansatz generates entanglement between all pairs of qubits through a structured pattern of two-qubit CNOT gates interleaved with single-qubit rotations. Entanglement is the mechanism by which a quantum circuit can represent correlations between features that no product-state (unentangled) circuit can capture. Whether these correlations are present in the compressed 4-dimensional feature representation that the circuit receives is an empirical question, but the theoretical capacity to represent them is a distinctive feature of the quantum architecture.

The expressibility of a parameterised quantum circuit — roughly, how uniformly it can cover the space of unitary transformations — has been studied systematically by Cerezo et al. (2021). StronglyEntanglingLayers with two repetitions achieves high expressibility relative to more constrained ansatze, which is why it is the standard choice in transfer learning architectures following the framework of Mari et al. (2020). High expressibility, however, comes with a trainability cost discussed in Section 5.

---

## 4. The Hybrid QTL Architecture in Theoretical Context

Mari et al. (2020) introduced the quantum transfer learning framework in direct analogy with classical transfer learning. The insight is that a quantum circuit is too limited to process raw image data but may be effective when operating on compressed classical representations. The quantum classifier is not a replacement for the classical backbone but an appendage that borrows the backbone's learned representations and adds its own processing before classification.

The theoretical novelty of QTL relative to a fully classical fine-tuned layer is the hypothesis that the quantum circuit introduces a different inductive bias. Specifically, the measurement of Pauli-Z expectation values over an entangled quantum state defines a non-linear function of the input features whose form is constrained by unitarity rather than by conventional activation function choices. Whether this different inductive bias benefits a particular classification task depends on the geometry of the class-conditional feature distributions in the input space.

In the plant disease context, the three classes produce distinguishable spectral and textural signatures in the ResNet feature space. The question is whether a 24-parameter quantum classifier with entanglement finds a decision boundary in the 4-dimensional compressed feature space that a 12-parameter classical linear classifier cannot. This is not guaranteed by any known theoretical result — it is precisely the empirical question the research aims to address, within the constraints that simulation imposes.

### 4.1 Parameter Efficiency as a Theoretical Claim

One frequently cited theoretical motivation for VQC-based classifiers is parameter efficiency: the argument that a quantum circuit can represent a complex function with fewer parameters than a classical network of equivalent capacity. This claim originates from results in quantum complexity theory showing that certain probability distributions can be sampled efficiently by shallow quantum circuits but require exponentially deep classical circuits to approximate.

For practical hybrid classifiers at the scale considered here, the parameter efficiency argument is more nuanced. A 24-parameter quantum classifier is not obviously more expressive than a 24-parameter classical multilayer perceptron of comparable depth. The relevant comparison is between the inductive biases of the two approaches: the quantum circuit's unitary constraint and entanglement structure versus the classical network's activation function and connectivity. These are qualitatively different computational mechanisms, and whether quantum inductive bias is better matched to a given data distribution remains an open research question.

The parameter count comparison between the hybrid model (roughly 24 quantum parameters plus a small number of classical parameters in the pre- and post-quantum layers) and the classical baseline (a single linear layer mapping 512 to 3 dimensions, totalling 1,539 parameters) does reflect a real difference in classifier-stage parameter counts. Whether this translates to a meaningful difference in generalisation performance depends on whether the 4-qubit compressed representation retains sufficient information for classification — which in turn depends on the quality of the pre-quantum linear compression, learned during training.

---

## 5. Trainability, Barren Plateaus and NISQ-Era Limitations

The most significant theoretical obstacle to scaling variational quantum circuits is the barren plateau phenomenon, first rigorously characterised by McClean et al. (2018). A barren plateau is a region of parameter space in which the gradient of the loss function with respect to any individual parameter is exponentially small in the number of qubits. When training by gradient descent, the optimiser receives vanishingly small updates and the circuit effectively ceases to learn.

McClean et al. (2018) showed that barren plateaus are generic for random initial parameters in circuits of high expressibility — precisely the regime targeted by StronglyEntanglingLayers. The severity grows with qubit count and circuit depth. For the 4-qubit, 2-layer architecture considered here, the barren plateau risk is relatively low compared to deeper circuits, though not absent. Proposed mitigation strategies include local cost functions that measure partial Pauli observable expectations, layer-by-layer initialisation and pre-training schemes that start the circuit close to the identity. None of these are universally effective.

Beyond barren plateaus, the NISQ constraints identified by Preskill (2018) set a ceiling on what hybrid classifiers can achieve in the near term. Physical qubits suffer gate errors, measurement errors and decoherence between gate applications. The statevector simulation used in this project operates without any of these noise sources, meaning its results represent an optimistic upper bound on what real hardware of the same qubit count would produce. Sebastianelli et al. (2021) noted this explicitly in their remote sensing analogue: simulation accuracy does not straightforwardly transfer to hardware accuracy, because circuit depth accumulates non-trivial error rates even on modern superconducting processors.

The constraint on dataset scope (three classes from PlantVillage rather than the full 38-class benchmark) also reflects a NISQ-era computational reality. The parameter-shift rule requires 2P = 48 circuit evaluations per gradient step, compared to a single forward-backward pass for a classical linear layer. On a CPU, this makes quantum simulation roughly two orders of magnitude slower per training step than equivalent classical computation, limiting the practical batch size and total training time within a semester project.

---

## 6. Implications, Limitations and the Scope of the Claim

The hybrid QTL framework carries theoretical implications that extend beyond the specific agricultural application. The most important is that by sharing the frozen backbone between both models, the experimental design isolates the contribution of the classifier head. This is a methodologically stronger basis for comparison than contrasting a quantum system end-to-end with a classical system end-to-end, because it disentangles feature extraction capacity from classification capacity.

There is, however, a significant limitation in the parameter efficiency claim that deserves explicit attention. The 512-to-4 compression in the pre-quantum layer is itself a classical operation that discards 99.2 per cent of the feature dimensions. The subsequent quantum processing operates on a representation that may already be too low-dimensional to support classification without the structural aid of entanglement. If the three-class problem is solvable from a 4-dimensional projection of ResNet features by a simple linear classifier, the quantum circuit adds complexity without corresponding benefit. If the problem is not solvable from that projection, the circuit's entanglement may genuinely help. These outcomes must be determined empirically, not assumed.

This tension between the theoretical promise of entanglement-based non-linearity and the bottleneck imposed by the NISQ qubit constraint is characteristic of the field at large. Bharti et al. (2022) survey NISQ algorithms and conclude that the theoretical advantage of variational algorithms over classical algorithms has not been unambiguously demonstrated for any practically relevant problem. The honest framing for a hybrid QTL experiment is therefore exploratory: it tests whether a particular quantum circuit adds value to a particular classical representation, without asserting that quantum processors are generally superior for image classification.

A further consideration is the role of the simulation substrate. PennyLane's `default.qubit` simulator performs exact statevector simulation, which is computationally feasible for four qubits but becomes exponentially expensive as qubit count grows. Exact simulation means that gradient estimates via the parameter-shift rule are noise-free — a condition that will not hold on any physical quantum device in the NISQ era. Results obtained on the simulator therefore reflect an idealised quantum processor and should be interpreted accordingly.

---

## 7. Conclusion

Hybrid quantum transfer learning occupies a theoretically interesting but practically constrained position in the landscape of machine learning. By coupling a frozen classical backbone with a variational quantum circuit, it creates a controlled setting in which the quantum circuit's contribution to classification can be isolated from the backbone's contribution to feature extraction. The theoretical foundations reviewed in this chapter — spanning classical transfer learning, variational quantum algorithms, angle encoding, entanglement-based expressibility, the parameter-shift gradient rule and the barren plateau phenomenon — together define both the promise and the limits of this approach.

The agricultural application domain offers a practically grounded context for asking whether a 24-parameter quantum classifier captures something that a classical linear classifier of comparable size does not. The theoretical answer is that this depends on the geometry of the class-conditional distributions in the 4-dimensional compressed feature space and on whether the circuit's unitary inductive bias is a better match for those distributions than a classical activation function. Neither question has a general answer; they must be resolved empirically for each specific dataset and architecture.

What the hybrid QTL framework does offer, theoretically, is a methodologically clean template for quantum-classical comparison studies. As quantum hardware matures and qubit counts grow, the same template can be applied with larger circuits, richer encodings and eventually with noise-affected hardware in the loop. The plant disease experiment examined in this chapter is, in that sense, a small but well-structured contribution to the longer project of understanding where, if anywhere, quantum circuits add genuine computational value to the classical machine learning toolkit.

---

## References

Bergholm, V., Izaac, J., Schuld, M., Gogolin, C., Ahmed, S., Ajith, V., Alam, M. S., Alonso-Linaje, G., AkashNarayanan, B., Asadi, A., & others. (2022). PennyLane: Automatic differentiation of hybrid quantum-classical computations. *arXiv preprint arXiv:1811.04968*.

Bharti, K., Cervera-Lierta, A., Kyaw, T. H., Haug, T., Alperin-Lea, S., Anand, A., Degroote, M., Heimonen, H., Kottmann, J. S., Menke, T., & others. (2022). Noisy intermediate-scale quantum algorithms. *Reviews of Modern Physics, 94*(1), 015004.

Biamonte, J., Wittek, P., Pancotti, N., Rebentrost, P., Wiebe, N., & Lloyd, S. (2017). Quantum machine learning. *Nature, 549*(7671), 195–202.

Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2021). Variational quantum algorithms. *Nature Reviews Physics, 3*(9), 625–644.

Farhi, E., & Neven, H. (2018). Classification with quantum neural networks on near-term processors. *arXiv preprint arXiv:1802.06002*.

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778.

Hughes, D., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv preprint arXiv:1511.08060*.

LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature, 521*(7553), 436–444.

Mari, A., Bromley, T. R., Izaac, J., Schuld, M., & Killoran, N. (2020). Transfer learning in hybrid classical-quantum neural networks. *Quantum, 4*, 340.

McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018). Barren plateaus in quantum neural network training landscapes. *Nature Communications, 9*(1), 4812.

Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419.

Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering, 22*(10), 1345–1359.

Preskill, J. (2018). Quantum computing in the NISQ era and beyond. *Quantum, 2*, 79.

Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. *Physical Review A, 99*(3), 032331.

Sebastianelli, A., Zaidenberg, D. A., Spiller, D., Le Saux, B., & Ullo, S. L. (2021). On circuit-based hybrid quantum neural networks for remote sensing imagery classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 15*, 565–580.
