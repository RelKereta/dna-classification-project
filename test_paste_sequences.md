# Test DNA Sequences for Clipboard Paste

## Test 1: Simple Sequence (Mammal)
Copy and paste this sequence using Ctrl+V in the GUI:
ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC

## Test 2: Multi-line FASTA Format (Bird)
Copy and paste this FASTA sequence - the GUI will automatically remove the header:
>Bird_Sample_COI
GCCCCCATAGCTTAACCCACAAAGCATGGCACTGAAGATGCCAAGATGGTACCTACTAT
ACCTGTGGGCAAAAGACTTAGTCCTAACCTTTCTATTGGTT

## Test 3: With Spaces and Newlines (Fish)
Copy and paste this messy sequence - the GUI will clean it automatically:
CATTTCGC GGTGACGC AGAGCCGT AATGGCGG CCGTGTGC AGAATGCT
GCGACAGG TTTCTCGT GCGCGCGC CGCTGTCA GACTGCTG TGTTCGCG
CGCA

## Test 4: Long Sequence (Insect - 200bp)
AAAATAAAGATATTGGAACTTTATATTTTATTTTTGGAGCTTGAGCTGGAATAGTTGGAACATCTTTAAGAATTTTAATTCGAGCTGAATTAGGACATCCAGGAGCATTAATTGGAGATGATCAAATTTATAATACTATTGTTACAGCTCATGCTTTTATTATAATTTTTTTTATAGTTATACCTATT

## Test 5: With Invalid Characters (will be cleaned)
Copy and paste this - numbers and X will be removed:
A123TCGX45ATCG67NNNATCG890ATCG

## Expected Behavior:
- Ctrl+V should paste and clean the sequence
- Click the "Paste" button to paste from clipboard
- FASTA headers (lines starting with >) are removed
- Spaces, newlines, and invalid characters are removed
- Only A, C, G, T remain in the sequence
