# DNA Sequence Classification Project

A supervised machine learning project for classifying DNA sequences into taxonomic groups using three different approaches: Multinomial Naive Bayes, CNN, and CNN-BiLSTM.

## Project Overview

**Goal**: Classify DNA sequences into 6 coarse taxonomic groups:
- Mammal
- Bird
- Fish
- Insect
- Plant
- Bacteria

**Dataset**: `data/dna_dataset.csv` (859 sequences, lengths 124-1000bp)

**Models**:
1. **Multinomial Naive Bayes** - Uses k-mer counting as features
2. **CNN** - Convolutional Neural Network for local motif detection
3. **CNN-BiLSTM** - Hybrid model combining local and long-range patterns

## Project Structure

```
Bijibiologi/
├── data/
│   ├── dna_dataset.csv              # Main dataset
│   ├── dna_dataset_expanded.csv     # Expanded dataset (6.4MB)
│   └── analysis/                     # Dataset analysis files
├── src/
│   ├── preprocessing.py              # Data loading and preprocessing
│   ├── models.py                     # CNN and CNN-BiLSTM architectures
│   ├── train_naive_bayes.py         # Naive Bayes training script
│   ├── train_cnn.py                  # CNN training script
│   ├── train_cnn_bilstm.py          # CNN-BiLSTM training script
│   └── evaluation.py                 # Evaluation and visualization utilities
├── gui/
│   └── dna_classifier_gui.py        # Interactive GUI application
├── web/
│   ├── app.py                        # Flask web application
│   ├── static/                       # CSS and JavaScript
│   └── templates/                    # HTML templates
├── scripts/
│   ├── train_all.py                  # Train all models at once
│   ├── example_prediction.py         # Example prediction script
│   ├── explore_dataset.py            # Dataset exploration
│   └── expand_dataset.py             # Dataset expansion utility
├── tests/
│   ├── debug/                        # Debug and diagnostic scripts
│   └── unit_tests/                   # Unit tests
├── notebooks/
│   └── dna_classification.ipynb     # Complete workflow notebook
├── results/
│   ├── figures/                      # Generated plots and confusion matrices
│   └── metrics/                      # Performance metrics (JSON)
├── models/                           # Saved trained models (.h5, .pkl)
├── report/                           # LaTeX and HTML reports
├── docs/                             # Additional documentation
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- numpy
- pandas
- scikit-learn
- tensorflow
- matplotlib
- seaborn
- jupyter

### 2. Data Preparation

The dataset is located in `data/dna_dataset.csv`. The dataset has the following columns:
- `sequence`: DNA sequence (A, C, G, T)
- `label`: Taxonomic group
- `species` (optional): Species name

## Usage

### Option 1: Jupyter Notebook (Recommended)

Run the complete workflow interactively:

```bash
cd notebooks
jupyter notebook dna_classification.ipynb
```

The notebook includes:
- Data exploration and visualization
- Training all three models
- Evaluation and comparison
- Result visualization

### Option 2: Interactive GUI 🎮 **NEW!**

Launch the graphical interface for easy predictions:

```bash
python gui/dna_classifier_gui.py
```

**Features**:
- Type or paste DNA sequences
- Upload FASTA files
- Choose from preset examples
- Generate random sequences
- See predictions from all models
- Visual probability bars

See [GUI_README.md](docs/GUI_README.md) for detailed instructions.

### Option 3: Individual Training Scripts

Train models separately:

```bash
# Train Naive Bayes
python src/train_naive_bayes.py

# Train CNN
python src/train_cnn.py

# Train CNN-BiLSTM
python src/train_cnn_bilstm.py
```

Models will be saved to `models/` directory.

### Option 4: Train All Models

```bash
python scripts/train_all.py
```

## Model Details

### 1. Multinomial Naive Bayes

- **Features**: K-mer counts (k=3,4,5,6)
- **Hyperparameters**: Grid search over alpha (Laplace smoothing)
- **Training time**: < 1 minute
- **Best for**: Fast baseline, interpretable results

### 2. CNN

- **Input**: One-hot encoded sequences (1000 × 4)
- **Architecture**: 
  - 3 Conv1D layers (kernels 8, 8, 4)
  - MaxPooling and BatchNormalization
  - GlobalMaxPooling + Dense layers
- **Training time**: 5-10 minutes
- **Best for**: Local motif detection

### 3. CNN-BiLSTM

- **Input**: One-hot encoded sequences (1000 × 4)
- **Architecture**:
  - 2 Conv1D layers for local features
  - Bidirectional LSTM for long-range dependencies
  - Dense layers for classification
- **Training time**: 10-20 minutes
- **Best for**: Capturing both local and long-range patterns

## Results

### Performance Metrics

All models are evaluated using:
- Overall accuracy
- Per-class precision, recall, F1-score
- Confusion matrices
- ROC-AUC (for neural models)

Results are saved in:
- `results/metrics/` - JSON files with detailed metrics
- `results/figures/` - Confusion matrices and comparison plots

### Expected Performance

Based on the balanced dataset:
- **Naive Bayes**: ~65-75% accuracy (baseline)
- **CNN**: ~75-85% accuracy
- **CNN-BiLSTM**: ~78-88% accuracy (best)

## Key Findings

1. **Easiest to distinguish**: Bacteria vs. Eukaryotes (large evolutionary distance)
2. **Hardest to distinguish**: Mammals vs. Birds (similar vertebrate COI sequences)
3. **Best model**: CNN-BiLSTM captures both local motifs and long-range patterns

## Reproducibility

All scripts use fixed random seeds:
```python
np.random.seed(42)
tf.random.set_seed(42)
```

Data is split stratified (70% train, 15% val, 15% test).

## Deliverables

1. ✓ Clean Python implementation (`src/` directory)
2. ✓ Jupyter notebook with complete workflow
3. ✓ All three models trained and evaluated
4. ✓ Visualization plots (confusion matrices, training curves)
5. ✓ Performance metrics (accuracy, precision, recall, F1)
6. → IEEE-style report (4-6 pages) - See `report/` directory

## Future Work

- **Attention mechanisms**: Identify important sequence regions
- **Transfer learning**: Use pre-trained genomic models
- **Data augmentation**: Reverse complement, simulated mutations
- **Multi-task learning**: Predict both species and taxonomic group
- **Ensemble methods**: Combine predictions from all three models

## References

1. DNA Barcoding: Hebert et al. (2003) - Biological identifications through DNA barcodes
2. CNN for genomics: Kelley et al. (2016) - Basset: Learning the regulatory code
3. LSTM for sequences: Hochreiter & Schmidhuber (1997) - Long short-term memory

## License

This project is for educational purposes as part of a machine learning course assignment.

## Contact

For questions or issues, please contact the project team.
