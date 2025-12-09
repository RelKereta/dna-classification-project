# DNA Classifier GUI

An interactive graphical interface for classifying DNA sequences using your trained models.

## Features

- **Manual Input**: Type or paste DNA sequences directly
- **Color-Coded Display**: A/C/G/T nucleotides shown in different colors
- **FASTA File Upload**: Load sequences from FASTA files
- **Preset Examples**: Quick access to example sequences from each taxonomic group
- **Random Generator**: Generate random DNA sequences for testing
- **Multi-Model Predictions**: See predictions from all 3 models simultaneously
- **Confidence Visualization**: Interactive probability bars for each class

## Requirements

```bash
pip install pygame
```

All other dependencies should already be installed from `requirements.txt`.

## Usage

### 1. Train Models First

Before using the GUI, you need trained models:

```bash
python train_all.py
```

This creates model files in the `models/` directory.

### 2. Launch the GUI

```bash
python dna_classifier_gui.py
```

### 3. Using the Interface

**Manual Input:**
- Click in the input box (turns blue)
- Type A, C, G, or T characters
- Letters are color-coded automatically
- Press Enter or click PREDICT button

**Load FASTA:**
- Click "LOAD FASTA" button
- Select a .fasta, .fa, or .fna file
- Sequence will be loaded automatically

**Use Presets:**
- Click any of the example buttons (Mammal, Bird, Fish, Insect, Plant, Bacteria)
- Pre-loaded sequence appears in input box
- Click PREDICT to see results

**Random Sequence:**
- Click "RANDOM" button
- Generates a 200bp random sequence
- Good for testing the interface

**View Predictions:**
- Results show predictions from all available models:
  - Naive Bayes (k-mer based)
  - CNN (if model is trained)
  - CNN-BiLSTM (if model is trained)
- Each prediction shows:
  - Predicted taxonomic group
  - Confidence percentage
  - Probability bars for all 6 classes

## Color Scheme

**Nucleotides:**
- A (Adenine): Teal
- C (Cytosine): Orange
- G (Guanine): Sky Blue
- T (Thymine): Vermillion

**Taxonomic Groups:**
- Mammal: Red
- Bird / Fish: Blue
- Insect: Yellow
- Plant: Green
- Bacteria: Purple

## Tips

1. **Minimum Length**: Sequences should be at least 50 base pairs
2. **Valid Characters**: Only A, C, G, T allowed (case-insensitive)
3. **Scrolling**: Long sequences auto-scroll in the input box
4. **Multi-Line Support**: Input box supports up to 80 visible characters

## Keyboard Shortcuts

- **Enter**: Make prediction
- **Backspace**: Delete last character
- **A/C/G/T**: Add nucleotides (when input box is active)

## Troubleshooting

**"Models not found" error:**
- Run `python train_all.py` first to create model files

**"TensorFlow models not available" warning:**
- Only Naive Bayes will work
- Install TensorFlow: `pip install tensorflow`
- Retrain neural models

**FASTA file not loading:**
- Ensure file format is correct (lines starting with '>' are headers)
- Check file permissions

## Screenshots

The GUI displays:
- Title and instructions at top
- Large DNA sequence input box with color coding
- Action buttons (PREDICT, CLEAR, LOAD FASTA, RANDOM)
- Preset example buttons
- Results panel showing all predictions with probability visualization

## Technical Details

- Built with Pygame
- 1200x800 resolution
- 30 FPS
- Real-time DNA sequence validation
- Lazy loading of models (loads on first prediction)
- Supports sequences up to 1000bp (truncated for neural models)

## Future Enhancements

Possible additions:
- Export predictions to CSV
- Batch processing multiple sequences
- Sequence alignment visualization
- Model confidence comparison
- History of predictions
- Dark mode theme
