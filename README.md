# Recurrent Neural Architectures: Sentiment Classification & Gradient Flow Diagnostics

This repository provides a comprehensive pipeline implemented in PyTorch for Natural Language Processing (NLP) and Sequence Modeling. The framework develops and benchmarks three primary classes of Recurrent Neural Networks (RNNs): Vanilla RNN, Gated Recurrent Unit (GRU), and Long Short-Term Memory (LSTM) for binary sentiment classification over text metrics. Additionally, it features an advanced **Backpropagation Through Time (BPTT) Diagnostic Pipeline** designed to monitor, extract, and visualize gradient flow across deep temporal steps, empirically validating the vanishing gradient phenomenon.

---

## 📑 Repository Structure
* `preprocessing.py` / Core Blocks: Rule-based alphanumeric text tokenizer, frequency-based vocabulary builder, and custom dynamic batch-level sequence padding (`collate_fn`).
* `models.py` / Network Blueprints: Fully connected sequential sequence classifiers utilizing PyTorch standard components (`nn.RNN`, `nn.GRU`, `nn.LSTM`) tied with packed sequence wrappers.
* `diagnostics.py` / Extraction Pipelines: Custom embedding tracking blocks (`DiagnosticRNN`, `DiagnosticLSTM`) designed to extract L2 gradient norms directly with respect to input time steps.
* `README.md`: Technical overview, mathematical foundations, and benchmark evaluation.

---

## 📊 Module 1: NLP Preprocessing & Dynamic Batch Padding

### 📌 System Overview
To feed variable-length text sentences into stable parallel network batch tensors, a custom tokenization and memory-efficient data engineering pipeline is constructed.

### ⚙️ Technical Blueprint
1. **Rule-Based Tokenizer:** Converts raw input strings to lower-case, uses regular expressions (`re.sub`) to strip punctuation and non-alphanumeric noise, and tokenizes strings via white-space splitting.
2. **Frequency Vocabulary Control:** Gathers token occurrences across training splits to build a strict mapping index. It retains the top $5000$ high-frequency words, allocating index `0` for `<pad>` tokens and index `1` for out-of-vocabulary (`<unk>`) words.
3. **Dynamic Padding (`collate_fn`):** Traditional pipelines use fixed global max-length padding, which wastes memory on short sequences. This pipeline tracks the length of sequences within each active batch and pads sequences (`pad_sequence`) only up to the longest token present in that specific batch.
4. **Sequence Packing:** Utilizes `pack_padded_sequence` before feeding arrays into recurrent layers. This forces PyTorch to bypass processing padding tokens during forward and backward passes, accelerating execution speeds and stabilizing backpropagation.

---

## 🏗️ Module 2: Recurrent Architectures & Structural Benchmarking

Three separate sequential text classification topologies are trained over a stratified split (Train, Validation, Test) of movie polarity reviews using the Adam optimizer ($lr=0.001$) combined with binary cross-entropy (`BCEWithLogitsLoss`).

### 1. Vanilla RNN Classifier
Processes sequence embedding lookups ($128$ hidden dimensions) using a standard linear recurrency step. The hidden state vector from the final valid time step ($h_{\text{final}}$) is extracted and projected through a dense layer to compute binary prediction logits.
* **Trainable Parameter Capacity:** Lowest structural footprint ($\sim 345,281$ parameters).

### 2. Gated Recurrent Unit (GRU) Classifier
Introduces update and reset gating mechanisms to selectively retain or discard sequence context across long temporal chains, stabilizing gradient pathways.
* **Trainable Parameter Capacity:** Moderate structural footprint ($\sim 394,817$ parameters).

### 3. Long Short-Term Memory (LSTM) Classifier
Deploys a multi-gate cell architecture (input, forget, and output gates) paired with an explicit memory cell ($c_t$). This creates a dedicated memory lane known as the **Constant Error Carousel (CEC)**, allowing long-term historical information to flow across time steps.
* **Trainable Parameter Capacity:** Highest structural footprint ($\sim 419,649$ parameters).

---

## 🎯 Module 3: Gradient Diagnostics & Temporal BPTT Analysis

### 📌 Mathematical Formulation
To measure gradient tracking capabilities across deep historical layers, the system instantiates specialized diagnostic networks. Instead of reading standard index tokens, the models extract full embedding representations ($E$) and enforce gradient tracking channels:

$$\text{Loss} = \mathcal{L}(f(E, T), Y)$$

$$\text{Gradients} = \nabla_{E} \mathcal{L} = \frac{\partial \mathcal{L}}{\partial E}$$

The extraction engine isolates sequences with a minimum length of 30 steps and computes the exact mean L2-norm of the loss gradient across every distinct time step:

$$\text{Norm}_{t} = \frac{1}{B} \sum_{b=1}^{B} ||\nabla_{E_{b, t}} \mathcal{L}||_{2}$$

### 📉 Empirical Results & Interpretation
The diagnostic script calculates the strict gradient scale ratio between the first step and the final step ($g_1 / g_{30}$) to determine signal retention:

| Architecture Topology | Initial Step Gradient ($g_1$) | Final Step Gradient ($g_{30}$) | Temporal Gradient Ratio ($g_1 / g_{30}$) | Geometric Implication |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla RNN Pipeline** | Low Retention | High Value | **~ 0.496** | **Severe Vanishing Gradient:** Loses over 50% of its gradient signal before reaching step 1. Cannot capture long-range contextual dependencies. |
| **LSTM Pipeline** | High Retention | High Value | **~ 0.809** | **Stable Signal Flow:** Retains over 80.9% of its initial gradient power across all 30 steps. The Constant Error Carousel successfully bypasses optimization blockades. |

---

## ⚙️ Requirements & Environment Setup
Ensure your local compute environment has the following analytical libraries compiled:
```bash
pip install numpy pandas matplotlib scikit-learn torch