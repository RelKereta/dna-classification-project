# Overleaf Figure Upload Checklist

## ✅ Required Figures for Your Report

Make sure these **4 figures** are uploaded to your Overleaf project in a folder named `figures`:

### 1. model_comparison_accuracy.png
- **Location in report:** Section 3.1 (Overall Performance Comparison)
- **Purpose:** Visual bar chart showing accuracy comparison across all models
- **Used in:** Figure after Table 1

### 2. per_class_f1_comparison.png
- **Location in report:** Section 3.2 (Per-Class Performance Analysis)
- **Purpose:** Visual comparison of F1 scores per taxonomic class
- **Used in:** Figure after Table 2

### 3. model_comparison.png
- **Location in report:** Section 3.3 (Confusion Matrix Analysis)
- **Purpose:** Side-by-side confusion matrices for all three models
- **Used in:** Figure 3 (confusion matrices)

### 4. cnn_bilstm_training_history.png
- **Location in report:** Section 3.4 (Training Dynamics)
- **Purpose:** Training/validation loss and accuracy curves for CNN-BiLSTM
- **Used in:** Figure 4 (training history)

---

## 📁 Folder Structure in Overleaf

Your Overleaf project should have this structure:

```
Your_Project/
├── DNA_Classification_Report_Overleaf.tex
└── figures/
    ├── model_comparison_accuracy.png
    ├── per_class_f1_comparison.png
    ├── model_comparison.png
    └── cnn_bilstm_training_history.png
```

---

## 🎯 Next Steps

1. ✅ Upload all 4 PNG files to Overleaf
2. ✅ Place them in a folder named `figures`
3. ✅ Click "Recompile" in Overleaf
4. ✅ Verify all figures appear correctly in the PDF

---

## 📊 Figures NOT Used (Optional - Available if Needed)

These figures are available but not currently referenced in the report:
- `cnn_bilstm_confusion_matrix.png` (redundant - covered by model_comparison.png)
- `cnn_confusion_matrix.png` (redundant - covered by model_comparison.png)
- `cnn_training_history.png` (could add if you want to show CNN training too)
- `naive_bayes_confusion_matrix.png` (redundant - covered by model_comparison.png)

---

## 🔍 Verification

After recompiling, your report should have:
- **Figure 1:** Model accuracy comparison (bar chart)
- **Figure 2:** Per-class F1 score comparison
- **Figure 3:** Confusion matrices for all models
- **Figure 4:** CNN-BiLSTM training history
