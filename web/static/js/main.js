// DNA Sequence Classifier - Main JavaScript

// DNA color mapping
const DNA_COLORS = {
    'A': '#00b894',  // Teal
    'C': '#e67e22',  // Orange
    'G': '#3498db',  // Sky Blue
    'T': '#e74c3c'   // Vermillion
};

// Class color mapping
const CLASS_COLORS = {
    'Mammal': '#e74c3c',
    'Bird': '#3498db',
    'Fish': '#1abc9c',
    'Insect': '#f1c40f',
    'Plant': '#2ecc71',
    'Bacteria': '#9b59b6'
};

// DOM Elements
const dnaInput = document.getElementById('dna-input');
const sequenceLength = document.getElementById('sequence-length');
const predictBtn = document.getElementById('predict-btn');
const clearBtn = document.getElementById('clear-btn');
const loadFastaBtn = document.getElementById('load-fasta-btn');
const randomBtn = document.getElementById('random-btn');
const presetBtns = document.querySelectorAll('.preset-btn');
const resultsPlaceholder = document.getElementById('results-placeholder');
const resultsContent = document.getElementById('results-content');
const loadingOverlay = document.getElementById('loading-overlay');
const fastaFileInput = document.getElementById('fasta-file-input');

// Update sequence length display
function updateSequenceLength() {
    const length = dnaInput.value.replace(/\s/g, '').length;
    sequenceLength.textContent = `Length: ${length} bp`;
}

// Color-code DNA sequence in textarea
function colorCodeSequence() {
    const sequence = dnaInput.value.toUpperCase();
    let coloredHTML = '';

    for (let char of sequence) {
        if (DNA_COLORS[char]) {
            coloredHTML += `<span style="color: ${DNA_COLORS[char]};">${char}</span>`;
        } else {
            coloredHTML += char;
        }
    }

    // Note: We can't directly color textarea content, but we update length
    updateSequenceLength();
}

// Validate DNA sequence
function validateSequence(seq) {
    seq = seq.toUpperCase().replace(/\s/g, '').replace(/\n/g, '');

    if (!seq) {
        return { valid: false, error: 'Please enter a DNA sequence' };
    }

    if (!/^[ACGT]+$/.test(seq)) {
        return { valid: false, error: 'Invalid characters! Only A, C, G, T allowed' };
    }

    if (seq.length < 50) {
        return { valid: false, error: 'Sequence too short (minimum 50 bp)' };
    }

    return { valid: true, sequence: seq };
}

// Show loading overlay
function showLoading() {
    loadingOverlay.style.display = 'flex';
}

// Hide loading overlay
function hideLoading() {
    loadingOverlay.style.display = 'none';
}

// Show error message
function showError(message) {
    resultsPlaceholder.style.display = 'none';
    resultsContent.style.display = 'block';
    resultsContent.innerHTML = `
        <div style="text-align: center; padding: 40px;">
            <div style="font-size: 48px; margin-bottom: 20px;">⚠️</div>
            <div style="font-size: 24px; color: #e74c3c; font-weight: 600;">${message}</div>
        </div>
    `;
}

// Display prediction results
function displayResults(data) {
    resultsPlaceholder.style.display = 'none';
    resultsContent.style.display = 'block';

    let html = '';

    // Iterate through each model's results
    for (const [modelName, result] of Object.entries(data.results)) {
        const accuracy = result.accuracy;
        let accClass = 'acc-low';
        if (accuracy > 60) accClass = 'acc-high';
        else if (accuracy > 40) accClass = 'acc-medium';

        const predClass = result.prediction;
        const confidence = (result.confidence * 100).toFixed(1);
        const predColor = CLASS_COLORS[predClass] || '#3498db';

        html += `
            <div class="model-result">
                <div class="model-header">
                    <span class="model-name">${modelName}</span>
                    <span class="model-accuracy ${accClass}">Test Acc: ${accuracy.toFixed(1)}%</span>
                </div>
                
                <div class="prediction-result" style="background: linear-gradient(135deg, ${predColor}22, ${predColor}44); color: ${predColor}; border: 3px solid ${predColor};">
                    ${predClass} (${confidence}%)
                </div>
                
                <div class="probabilities-grid">
        `;

        // Add probability bars for each class
        data.class_names.forEach((className, idx) => {
            const prob = result.probabilities[idx];
            const percentage = (prob * 100).toFixed(1);
            const barColor = CLASS_COLORS[className] || '#3498db';

            html += `
                <div class="probability-item">
                    <div class="prob-label">
                        <span>${className}</span>
                        <span>${percentage}%</span>
                    </div>
                    <div class="prob-bar-container">
                        <div class="prob-bar" style="width: ${percentage}%; background: linear-gradient(90deg, ${barColor}, ${barColor}dd);"></div>
                    </div>
                </div>
            `;
        });

        html += `
                </div>
            </div>
        `;
    }

    resultsContent.innerHTML = html;
}

// Make prediction
async function makePrediction() {
    const validation = validateSequence(dnaInput.value);

    if (!validation.valid) {
        showError(validation.error);
        return;
    }

    showLoading();

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                sequence: validation.sequence
            })
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
        } else {
            showError(data.error || 'Prediction failed');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Clear input
function clearInput() {
    dnaInput.value = '';
    updateSequenceLength();
    resultsPlaceholder.style.display = 'flex';
    resultsContent.style.display = 'none';
    resultsContent.innerHTML = '';
}

// Load random sequence
async function loadRandomSequence() {
    showLoading();

    try {
        const response = await fetch('/api/random_sequence?length=200');
        const data = await response.json();

        if (data.success) {
            dnaInput.value = data.sequence;
            updateSequenceLength();
        } else {
            showError('Failed to generate random sequence');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Load preset sequence
async function loadPreset(presetName) {
    showLoading();

    try {
        const response = await fetch(`/api/preset/${presetName}`);
        const data = await response.json();

        if (data.success) {
            dnaInput.value = data.sequence;
            updateSequenceLength();
        } else {
            showError('Failed to load preset sequence');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Handle FASTA file upload
async function handleFastaUpload(file) {
    showLoading();

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload_fasta', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            dnaInput.value = data.sequence;
            updateSequenceLength();
        } else {
            showError(data.error || 'Failed to upload FASTA file');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    } finally {
        hideLoading();
    }
}

// Event Listeners
dnaInput.addEventListener('input', colorCodeSequence);

predictBtn.addEventListener('click', makePrediction);

clearBtn.addEventListener('click', clearInput);

randomBtn.addEventListener('click', loadRandomSequence);

loadFastaBtn.addEventListener('click', () => {
    fastaFileInput.click();
});

fastaFileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleFastaUpload(file);
    }
    // Reset file input
    e.target.value = '';
});

presetBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const presetName = btn.getAttribute('data-preset');
        loadPreset(presetName);
    });
});

// Allow Enter key to submit
dnaInput.addEventListener('keydown', (e) => {
    if (e.ctrlKey && e.key === 'Enter') {
        makePrediction();
    }
});

// Initialize
updateSequenceLength();
