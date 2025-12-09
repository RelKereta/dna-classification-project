# Enhanced DNA Classifier GUI - User Guide

## Overview
The DNA Sequence Classifier now features an enhanced pygame GUI optimized for **1800x1100** screen resolution with modern visual design, rounded buttons, shadow effects, and improved layout based on the design mockup.

## Key Enhancements

### Visual Improvements
- ✨ **Larger Screen**: Optimized for 1800x1100 resolution (up from 1200x900)
- 🎨 **Modern Buttons**: Rounded corners with shadow effects
- 📏 **Better Layout**: Increased spacing and larger UI elements
- 🔤 **Improved Typography**: Larger fonts (64px title, 36px DNA text, 28px buttons)
- 🎯 **Enhanced Colors**: Matching the design mockup

### Layout Changes
| Element | Previous | Enhanced |
|---------|----------|----------|
| Screen Size | 1200x900 | **1800x1100** |
| Input Box | 1100x120 | **1650x160** |
| Action Buttons | 180x50 | **280x60** |
| Preset Buttons | 160x45 | **360x60** |
| Results Area | 1100x330 | **1650x410** |
| Title Font | 48px | **64px** |
| DNA Text Font | 32px | **36px** |

## Button Colors (Matching Design)

### Action Buttons
- **Predict**: Green (#2ECC71)
- **Clear**: Red (#E74C3c)
- **Load Fasta**: Blue (#3498DB)
- **Random**: Purple (#9B59B6)

### Class Preset Buttons
- **Mammal**: Orange (#E67E22)
- **Bird**: Orange (#E67E22)
- **Fish**: Blue (#3498DB)
- **Insect**: Yellow (#F1C40F)
- **Plant**: Green (#2ECC71)  
- **Bacteria**: Purple (#9B59B6)

## Features

### DNA Input
- Large, prominent input box with colored border
- Real-time color-coded nucleotide display:
  - **A** (Adenine): Teal
  - **C** (Cytosine): Orange
  - **G** (Guanine): Sky Blue
  - **T** (Thymine): Vermillion
- Displays up to 120 characters with automatic wrapping
- Length counter below input box

### Buttons
- **Rounded corners** (12px border radius)
- **Shadow effects** for depth
- **Hover effects** - buttons brighten when mouse hovers
- **Color-coded borders** matching button function

### Results Display
- Large results area (1650x410px)
- Rounded corners with shadow
- Shows predictions from all available models:
  - Naive Bayes (73.6% accuracy)
  - CNN (if trained)
  - CNN-BiLSTM (if trained)
- Color-coded confidence bars for each taxonomic class

## Usage

### Running the GUI
```bash
python dna_classifier_gui.py
```

### Controls
- **Click input box** to activate DNA entry
- **Type A, C, G, T** to enter nucleotides
- **Enter key** or **Predict button** to classify
- **Preset buttons** load example sequences
- **Random button** generates 200bp random sequence
- **Clear button** resets everything

### Required Models
The GUI needs trained models in the `models/` directory:
```bash
python train_all.py  # Train all models first
```

## Visual Design Elements

### Shadows
- Input box: 3px offset shadow
- Buttons: 4px offset shadow
- Results area: 3px offset shadow

### Border Radius
- Input box: 10px
- Buttons: 12px
- Results area: 15px

### Color Scheme
- Background: Light Gray (#F0F0F0)
- Text: Black (#000000) and Dark Gray (#646464)
- Borders: Dark Gray (#646464)
- Active input border: Blue (#3498DB)

## Keyboard Shortcuts
- **Enter**: Make prediction
- **Backspace**: Delete last character
- **A/C/G/T**: Add nucleotides (case-insensitive)

## Screen Requirements
- **Recommended**: 1800x1100 or higher
- **Minimum**: 1920x1080 display
- Works best on larger monitors

## Tips for Best Experience
1. Use the preset buttons to quickly test different taxonomic groups
2. The Naive Bayes model is most reliable (73.6% accuracy)
3. CNN models have lower accuracy (~20%) - results shown for comparison
4. Input box supports multi-line display for long sequences
5. Hover over buttons to see visual feedback before clicking

## Troubleshooting

**GUI doesn't fit on screen:**
- Ensure your display is at least 1920x1080
- Check display scaling settings in Windows

**Models not loading:**
- Run `python train_all.py` firstto create model files
- Check that `models/` directory exists

**Buttons not responding:**
- Make sure pygame window has focus
- Click inside the window before using keyboard

## Technical Details
- **Framework**: Pygame 2.x
- **Resolution**: 1800x1100 (16:10 aspect ratio)
- **Frame Rate**: 30 FPS
- **Font**: Pygame default (scalable)
- **Input Capacity**: Unlimited (displays last 120 characters)

## Comparison with Previous Version

| Feature | Previous | Enhanced |
|---------|----------|----------|
| Window Size | Small (1200x900) | Large (1800x1100) |
| Button Style | Simple rectangles | Rounded with shadows |
| Input Box | Basic border | Stylized with shadow |
| Visual Hierarchy | Compact | Spacious with better flow |
| Hover Effects | Basic brightness | Enhanced glow effect |
| Color Scheme | Mixed | Consistent with design |

---

Enjoy classifying DNA sequences with the enhanced, modern interface! 🧬
