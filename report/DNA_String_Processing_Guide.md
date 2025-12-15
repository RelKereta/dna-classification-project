# DNA String Processing Guide
## How the Models Take in DNA Sequences

This document explains the complete pipeline of how DNA sequences (strings) are processed from raw input to model predictions in the DNA Classification Project.

---

## Table of Contents

1. [Overview](#overview)
2. [Input Format & Validation](#input-format--validation)
3. [Preprocessing Pipeline](#preprocessing-pipeline)
4. [Model-Specific Processing](#model-specific-processing)
5. [Prediction Flow](#prediction-flow)
6. [Complete Example](#complete-example)

---

## Overview

The DNA Classification Project uses **three different machine learning models** to classify DNA sequences into taxonomic groups (Bacteria, Bird, Fish, Insect, Mammal, Plant):

1. **Naive Bayes** - Uses k-mer frequency features
2. **CNN (Convolutional Neural Network)** - Uses one-hot encoded sequences
3. **CNN-BiLSTM (Hybrid)** - Uses one-hot encoded sequences with temporal modeling

Each model requires the DNA string to be **transformed differently** before it can make predictions.

---

## Input Format & Validation

### Raw DNA String

DNA sequences are input as **strings of nucleotide characters**:

```
Example: "ATCGATCGATCG..."
```

### Validation Steps

Before processing, all DNA sequences go through validation ([preprocessing.py:L39-42](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/preprocessing.py#L39-42)):

1. **Character Validation**: Only `A`, `C`, `G`, `T` characters are allowed
2. **Case Normalization**: All characters are converted to uppercase
3. **Missing Data**: Sequences with missing/null values are removed
4. **Length Check**: Minimum sequence length of 50 base pairs (bp) required

```python
def is_valid_sequence(seq):
    return set(str(seq).upper()).issubset({'A', 'C', 'G', 'T'})
```

---

## Preprocessing Pipeline

### Step 1: Data Loading & Splitting

The dataset is loaded from CSV and split into training, validation, and test sets:

- **Training**: 70% of data
- **Validation**: 15% of data  
- **Test**: 15% of data

**Stratified splitting** ensures each set has proportional representation of all classes.

### Step 2: Label Encoding

Text labels (e.g., "Mammal", "Bird") are converted to integers:

```python
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

# Example mapping:
# 'Bacteria' → 0
# 'Bird' → 1
# 'Fish' → 2
# 'Insect' → 3
# 'Mammal' → 4
# 'Plant' → 5
```

---

## Model-Specific Processing

### Method 1: K-mer Extraction (Naive Bayes)

> [!NOTE]
> K-mers are **overlapping subsequences** of length k extracted from the DNA string.

#### How It Works

For a DNA sequence with k=4:

**Input DNA String:**
```
ATCGATCG
```

**K-mer Extraction Process** ([preprocessing.py:L92-108](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/preprocessing.py#L92-108)):

```python
def extract_kmers(sequences, k=4):
    kmer_sequences = []
    for seq in sequences:
        seq = str(seq).upper()
        kmers = [seq[i:i+k] for i in range(len(seq) - k + 1)]
        kmer_sequences.append(' '.join(kmers))
    return kmer_sequences
```

**Sliding Window:**
```
Position 0-3: ATCG
Position 1-4: TCGA
Position 2-5: CGAT
Position 3-6: GATC
Position 4-7: ATCG
```

**K-mer String Output:**
```
"ATCG TCGA CGAT GATC ATCG"
```

#### Vectorization

The k-mer strings are then converted to **count vectors** using `CountVectorizer`:

1. Build vocabulary of all possible k-mers from training data (max 5000 features)
2. Each sequence becomes a vector counting occurrences of each k-mer
3. This creates a **sparse matrix** where each row is a sequence and each column is a k-mer count

**Example Vector Representation:**

| Sequence | ATCG | TCGA | CGAT | GATC | ... |
|----------|------|------|------|------|-----|
| Seq 1    | 2    | 1    | 1    | 1    | ... |
| Seq 2    | 0    | 3    | 2    | 0    | ... |

#### Training Parameters

- **Best k-mer size**: 6 (determined by grid search)
- **Smoothing (alpha)**: 1.0
- **Max features**: 5000 k-mers
- **Model**: Multinomial Naive Bayes

---

### Method 2: One-Hot Encoding (CNN & CNN-BiLSTM)

> [!NOTE]
> One-hot encoding converts each nucleotide into a **binary vector**, creating a 2D matrix representation of the sequence.

#### How It Works

Each nucleotide is mapped to a 4-dimensional binary vector ([preprocessing.py:L152-180](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/preprocessing.py#L152-180)):

**Nucleotide Mapping:**
```
A → [1, 0, 0, 0]
C → [0, 1, 0, 0]
G → [0, 0, 1, 0]
T → [0, 0, 0, 1]
```

**Example DNA String:**
```
ATCG
```

**One-Hot Encoded Matrix (4 × 4):**

```
Position:  0  1  2  3
        ┌──────────────┐
    A   │ 1  0  0  0   │
    C   │ 0  0  1  0   │
    G   │ 0  0  0  1   │
    T   │ 0  1  0  0   │
        └──────────────┘
```

#### Implementation

```python
def one_hot_encode(sequences, max_length=1000):
    n_samples = len(sequences)
    encoded = np.zeros((n_samples, max_length, 4), dtype=np.float32)
    
    nucleotide_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    for i, seq in enumerate(sequences):
        seq = str(seq).upper()
        seq_len = min(len(seq), max_length)
        
        for j, nucleotide in enumerate(seq[:seq_len]):
            if nucleotide in nucleotide_map:
                encoded[i, j, nucleotide_map[nucleotide]] = 1.0
    
    return encoded
```

#### Key Features

- **Fixed length**: All sequences are padded/truncated to 1000 bp
- **3D tensor output**: Shape is `(num_sequences, 1000, 4)`
  - Dimension 1: Number of sequences in batch
  - Dimension 2: Position in sequence (0-999)
  - Dimension 3: Nucleotide encoding (4 channels)
- **Padding**: Shorter sequences are zero-padded at the end
- **Truncation**: Longer sequences are cut at 1000 bp

---

## Model-Specific Processing

### 1. Naive Bayes Model

**Input Processing Flow:**

```mermaid
graph LR
    A[DNA String] --> B[K-mer Extraction k=6]
    B --> C[CountVectorizer]
    C --> D[Sparse Matrix 5000 features]
    D --> E[Multinomial NB]
    E --> F[Class Probabilities]
```

**Architecture:**
- **Type**: Multinomial Naive Bayes
- **Features**: K-mer counts (5000 features)
- **Input shape**: `(n_samples, 5000)` sparse matrix
- **Output**: Probability distribution over 6 classes

**Training Details:**
- K-mer size optimized via grid search (best: k=6)
- Laplace smoothing (alpha=1.0)
- Trained on k-mer frequency features

---

### 2. CNN Model

**Input Processing Flow:**

```mermaid
graph LR
    A[DNA String] --> B[One-Hot Encode]
    B --> C[3D Tensor: 1000 x 4]
    C --> D[Conv1D Layers]
    D --> E[Pooling Layers]
    E --> F[Global Max Pool]
    F --> G[Dense Layers]
    G --> H[Softmax Output]
```

**Architecture** ([models.py:L12-61](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/models.py#L12-61)):

1. **Input Layer**: `(1000, 4)` one-hot encoded sequence
2. **Conv1D Block 1**: 128 filters, kernel size 8 (captures 8bp motifs)
   - Batch normalization
   - Max pooling (pool size 4)
   - Dropout (0.3)
3. **Conv1D Block 2**: 128 filters, kernel size 8
   - Batch normalization
   - Max pooling (pool size 4)
   - Dropout (0.3)
4. **Conv1D Block 3**: 64 filters, kernel size 4 (finer patterns)
   - Batch normalization
   - Dropout (0.3)
5. **Global Max Pooling**: Aggregates features across entire sequence
6. **Dense Layer**: 64 neurons, ReLU activation
7. **Output Layer**: 6 neurons, Softmax activation

**What the CNN Learns:**
- **Local patterns**: Convolutional filters detect DNA motifs (short recurring patterns)
- **Hierarchical features**: Deeper layers combine low-level motifs into higher-level patterns
- **Position-invariant**: Max pooling makes detection independent of exact position

---

### 3. CNN-BiLSTM Model

**Input Processing Flow:**

```mermaid
graph LR
    A[DNA String] --> B[One-Hot Encode]
    B --> C[3D Tensor: 1000 x 4]
    C --> D[Conv1D Layers]
    D --> E[Max Pooling]
    E --> F[Bidirectional LSTM]
    F --> G[Dense Layers]
    G --> H[Softmax Output]
```

**Architecture** ([models.py:L64-110](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/models.py#L64-110)):

1. **Input Layer**: `(1000, 4)` one-hot encoded sequence
2. **Conv1D Block 1**: 128 filters, kernel size 8
   - Batch normalization
   - Max pooling (pool size 4)
   - Dropout (0.3)
3. **Conv1D Block 2**: 64 filters, kernel size 8
   - Batch normalization
   - Max pooling (pool size 4)
   - Dropout (0.3)
4. **Bidirectional LSTM**: 64 units (128 total with both directions)
   - Processes sequence forwards and backwards
   - Captures long-range dependencies
   - Recurrent dropout (0.3)
5. **Dense Layer**: 64 neurons, ReLU activation
6. **Output Layer**: 6 neurons, Softmax activation

**What Makes It Hybrid:**
- **CNN component**: Extracts local DNA motifs and patterns
- **BiLSTM component**: Models sequential dependencies and context
- **Advantage**: Combines spatial feature extraction with temporal modeling

---

## Prediction Flow

### Complete Pipeline (GUI Example)

When a user enters a DNA sequence in the GUI, here's the complete flow:

#### 1. User Input

```python
dna_input = "ATCGATCGATCGATCG..."  # User types or loads sequence
```

#### 2. Validation

```python
seq, error = validate_sequence(dna_input)
# Checks: valid characters, minimum length, removes whitespace
```

#### 3. Model Loading

```python
# Lazy loading of models
nb_model = pickle.load('models/naive_bayes_model.pkl')
nb_vectorizer = pickle.load('models/naive_bayes_vectorizer.pkl')
cnn_model = keras.models.load_model('models/cnn_model.h5')
cnn_bilstm_model = keras.models.load_model('models/cnn_bilstm_model.h5')
```

#### 4. Parallel Predictions

All three models predict simultaneously:

**Naive Bayes:**
```python
# Extract k-mers (k=6)
kmers = extract_kmers([sequence], k=6)
# Returns: ["ATCGAT TCGATC CGATCG ..."]

# Vectorize
X = nb_vectorizer.transform(kmers)
# Returns: Sparse matrix (1, 5000)

# Predict
pred_proba = nb_model.predict_proba(X)[0]
# Returns: [0.05, 0.12, 0.03, 0.68, 0.10, 0.02]
```

**CNN:**
```python
# One-hot encode
X = one_hot_encode([sequence], max_length=1000)
# Returns: Array (1, 1000, 4)

# Predict
pred_proba = cnn_model.predict(X)[0]
# Returns: [0.08, 0.15, 0.04, 0.62, 0.09, 0.02]
```

**CNN-BiLSTM:**
```python
# One-hot encode (same as CNN)
X = one_hot_encode([sequence], max_length=1000)
# Returns: Array (1, 1000, 4)

# Predict
pred_proba = cnn_bilstm_model.predict(X)[0]
# Returns: [0.06, 0.14, 0.05, 0.65, 0.08, 0.02]
```

#### 5. Result Aggregation

```python
results = {
    'Naive Bayes': {
        'probabilities': [0.05, 0.12, 0.03, 0.68, 0.10, 0.02],
        'prediction': 'Insect',
        'confidence': 0.68
    },
    'CNN': {
        'probabilities': [0.08, 0.15, 0.04, 0.62, 0.09, 0.02],
        'prediction': 'Insect',
        'confidence': 0.62
    },
    'CNN-BiLSTM': {
        'probabilities': [0.06, 0.14, 0.05, 0.65, 0.08, 0.02],
        'prediction': 'Insect',
        'confidence': 0.65
    }
}
```

#### 6. Display Results

Users can navigate between model predictions using arrow buttons in the GUI.

---

## Complete Example

Let's trace a real DNA sequence through the entire pipeline:

### Input Sequence

```
ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC
```

This is a 100bp mammal sequence from the preset examples.

---

### Naive Bayes Processing

**Step 1: K-mer Extraction (k=6)**

```
ATCCTT TCCTT CCCTTT CCTTTG CTTTGG TTTGGA ...
```

Total k-mers: 100 - 6 + 1 = **95 k-mers**

**Step 2: Vectorization**

Each k-mer is looked up in the vocabulary of 5000 possible 6-mers:

```
ATCCTT: count = 1
TCCTT:  count = 1
GGAGCC: count = 1
...
```

Creates a sparse vector of length 5000 with 95 non-zero entries (some k-mers may repeat).

**Step 3: Naive Bayes Prediction**

The model calculates:

```
P(Mammal | k-mer counts) ∝ P(k-mer counts | Mammal) × P(Mammal)
```

For each of the 6 classes, then normalizes to get probabilities.

**Output:**
```python
{
    'prediction': 'Mammal',
    'confidence': 0.85,
    'probabilities': [0.02, 0.03, 0.04, 0.01, 0.85, 0.05]
}
```

---

### CNN Processing

**Step 1: One-Hot Encoding**

Each nucleotide becomes a 4D vector, creating a matrix:

```
Shape: (1, 1000, 4)
First position (A): [1, 0, 0, 0]
Second position (T): [0, 0, 0, 1]
Third position (C): [0, 1, 0, 0]
...
Positions 101-1000: [0, 0, 0, 0] (padding)
```

**Step 2: Convolutional Processing**

- **Layer 1**: 128 filters slide over the sequence, detecting 8bp patterns
  - Output shape: (1, 250, 128) after pooling
- **Layer 2**: 128 filters detect higher-level patterns
  - Output shape: (1, 62, 128) after pooling
- **Layer 3**: 64 filters for fine details
  - Output shape: (1, 62, 64)

**Step 3: Global Max Pooling**

Extracts the maximum activation from each filter across the entire sequence:
- Output shape: (1, 64)

**Step 4: Dense Classification**

The 64 features are fed through dense layers:
- Dense(64) → Dense(6, softmax)

**Output:**
```python
{
    'prediction': 'Mammal',
    'confidence': 0.82,
    'probabilities': [0.03, 0.04, 0.05, 0.02, 0.82, 0.04]
}
```

---

### CNN-BiLSTM Processing

**Step 1-2: Same as CNN**

One-hot encoding and initial convolutional layers.

After Conv layers: Shape is (1, 62, 64)

**Step 3: Bidirectional LSTM**

- **Forward LSTM**: Processes positions 0→61, learns left-to-right patterns
- **Backward LSTM**: Processes positions 61→0, learns right-to-left patterns
- Concatenates outputs: 64 + 64 = 128 features

**Step 4: Dense Classification**

The 128 LSTM features are fed through dense layers:
- Dense(64) → Dense(6, softmax)

**Output:**
```python
{
    'prediction': 'Mammal',
    'confidence': 0.87,
    'probabilities': [0.02, 0.03, 0.04, 0.01, 0.87, 0.03]
}
```

---

## Summary Comparison

| Aspect | Naive Bayes | CNN | CNN-BiLSTM |
|--------|-------------|-----|------------|
| **Input Processing** | K-mer extraction | One-hot encoding | One-hot encoding |
| **Feature Type** | Frequency counts | Spatial patterns | Spatial + temporal |
| **Input Shape** | (batch, 5000) | (batch, 1000, 4) | (batch, 1000, 4) |
| **Best For** | Fast predictions | Local motif detection | Long-range dependencies |
| **Training Speed** | Very fast | Moderate | Slow |
| **Inference Speed** | Very fast | Fast | Moderate |
| **Interpretability** | High | Low | Very low |
| **Memory Usage** | Low | Moderate | High |

---

## Key Takeaways

> [!IMPORTANT]
> **Different models require different DNA string representations:**
> - **Naive Bayes**: Treats DNA as "words" (k-mers) in a document
> - **CNN**: Treats DNA as a spatial grid of nucleotides
> - **CNN-BiLSTM**: Treats DNA as a sequential pattern with temporal dependencies

> [!TIP]
> **Why use multiple models?**
> - Each model captures different aspects of the DNA sequence
> - Ensemble predictions can be more robust than any single model
> - Comparing predictions helps identify uncertain classifications

> [!NOTE]
> **Processing is optimized for batch predictions:**
> - All models can process multiple sequences simultaneously
> - One-hot encoding is vectorized using NumPy
> - K-mer extraction uses efficient string operations

---

## File References

- **Preprocessing**: [src/preprocessing.py](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/preprocessing.py)
- **Model Architectures**: [src/models.py](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/models.py)
- **Naive Bayes Training**: [src/train_naive_bayes.py](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/train_naive_bayes.py)
- **CNN Training**: [src/train_cnn.py](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/train_cnn.py)
- **CNN-BiLSTM Training**: [src/train_cnn_bilstm.py](file:///c:/Users/ASUS/Downloads/Bijibiologi/src/train_cnn_bilstm.py)
- **GUI Implementation**: [gui/dna_classifier_gui.py](file:///c:/Users/ASUS/Downloads/Bijibiologi/gui/dna_classifier_gui.py)

---

*Last Updated: 2025-12-10*
