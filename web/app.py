"""
DNA Sequence Classifier Web Application
Flask backend for serving the web GUI and model predictions
"""

from flask import Flask, render_template, request, jsonify
import os
import sys
import pickle
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append('src')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global model storage
models = {
    'loaded': False,
    'nb_model': None,
    'nb_vectorizer': None,
    'cnn_model': None,
    'cnn_bilstm_model': None,
    'class_names': ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']
}

# Preset sequences
PRESET_SEQUENCES = {
    'Mammal': 'ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC',
    'Bird': 'GCCCCCATAGCTTAACCCACAAAGCATGGCACTGAAGATGCCAAGATGGTACCTACTATACCTGTGGGCAAAAGACTTAGTCCTAACCTTTCTATTGGTT',
    'Fish': 'CATTTCGCGGTGACGCAGAGCCGTAATGGCGGCCGTGTGCAGAATGCTGCGACAGGTTTCTCGTGCGCGCGCCGCTGTCAGACTGCTGTGTTCGCGCGCA',
    'Insect': 'AAAATAAAGATATTGGAACTTTATATTTTATTTTTGGAGCTTGAGCTGGAATAGTTGGAACATCTTTAAGAATTTTAATTCGAGCTGAATTAGGACATCC',
    'Plant': 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC',
    'Bacteria': 'ATGGCCGTTAAAGCCTCCGGGCGTTTTGTCCCTCCGTCAGCATTTACCGCAGGCACCGGTAAGACGTTTACCGGTGCTTATGCATGGAACGCGCCACGCG'
}


def load_models():
    """Load all trained models"""
    if models['loaded']:
        return True
    
    try:
        # Check if models exist
        if not os.path.exists('models/naive_bayes_model.pkl'):
            print("Warning: Models not found! Train models first using train_all.py")
            return False
        
        # Load Naive Bayes
        with open('models/naive_bayes_model.pkl', 'rb') as f:
            models['nb_model'] = pickle.load(f)
        with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
            models['nb_vectorizer'] = pickle.load(f)
        
        # Load CNN models (requires tensorflow)
        try:
            from tensorflow import keras
            if os.path.exists('models/cnn_model.h5'):
                models['cnn_model'] = keras.models.load_model('models/cnn_model.h5')
            if os.path.exists('models/cnn_bilstm_model.h5'):
                models['cnn_bilstm_model'] = keras.models.load_model('models/cnn_bilstm_model.h5')
        except Exception as e:
            print(f"Warning: TensorFlow models not available: {e}")
        
        models['loaded'] = True
        print("Models loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading models: {e}")
        return False


def validate_sequence(seq):
    """Validate DNA sequence"""
    seq = seq.upper().replace(' ', '').replace('\n', '').replace('\r', '')
    if not seq:
        return None, "Please enter a DNA sequence"
    if not all(c in 'ACGT' for c in seq):
        return None, "Invalid characters! Only A, C, G, T allowed"
    if len(seq) < 50:
        return None, "Sequence too short (minimum 50 bp)"
    return seq, None


def predict_sequence(sequence):
    """Make predictions using all available models"""
    if not load_models():
        return None, "Models not loaded"
    
    try:
        from src.preprocessing import extract_kmers, one_hot_encode
        
        results = {}
        
        # Naive Bayes prediction
        if models['nb_model'] and models['nb_vectorizer']:
            k = 6  # Must match training k value
            kmers = extract_kmers([sequence], k)
            X = models['nb_vectorizer'].transform(kmers)
            pred_proba = models['nb_model'].predict_proba(X)[0]
            results['Naive Bayes'] = {
                'probabilities': pred_proba.tolist(),
                'prediction': models['class_names'][np.argmax(pred_proba)],
                'confidence': float(np.max(pred_proba)),
                'accuracy': 73.6
            }
        
        # CNN prediction
        if models['cnn_model']:
            X = one_hot_encode([sequence], max_length=1000)
            pred_proba = models['cnn_model'].predict(X, verbose=0)[0]
            results['CNN'] = {
                'probabilities': pred_proba.tolist(),
                'prediction': models['class_names'][np.argmax(pred_proba)],
                'confidence': float(np.max(pred_proba)),
                'accuracy': 16.3
            }
        
        # CNN-BiLSTM prediction
        if models['cnn_bilstm_model']:
            X = one_hot_encode([sequence], max_length=1000)
            pred_proba = models['cnn_bilstm_model'].predict(X, verbose=0)[0]
            results['CNN-BiLSTM'] = {
                'probabilities': pred_proba.tolist(),
                'prediction': models['class_names'][np.argmax(pred_proba)],
                'confidence': float(np.max(pred_proba)),
                'accuracy': 26.4
            }
        
        return results, None
        
    except Exception as e:
        return None, f"Prediction error: {str(e)}"


@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    data = request.get_json()
    sequence = data.get('sequence', '')
    
    # Validate sequence
    seq, error = validate_sequence(sequence)
    if error:
        return jsonify({'success': False, 'error': error}), 400
    
    # Make predictions
    results, error = predict_sequence(seq)
    if error:
        return jsonify({'success': False, 'error': error}), 500
    
    return jsonify({
        'success': True,
        'results': results,
        'class_names': models['class_names'],
        'sequence_length': len(seq)
    })


@app.route('/api/random_sequence')
def api_random_sequence():
    """Generate random DNA sequence"""
    length = request.args.get('length', 200, type=int)
    sequence = ''.join(np.random.choice(['A', 'C', 'G', 'T'], length))
    return jsonify({'success': True, 'sequence': sequence})


@app.route('/api/preset/<name>')
def api_preset(name):
    """Get preset sequence"""
    if name in PRESET_SEQUENCES:
        return jsonify({'success': True, 'sequence': PRESET_SEQUENCES[name]})
    return jsonify({'success': False, 'error': 'Preset not found'}), 404


@app.route('/api/upload_fasta', methods=['POST'])
def api_upload_fasta():
    """Handle FASTA file upload"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected'}), 400
    
    try:
        content = file.read().decode('utf-8')
        lines = content.split('\n')
        sequence = ''.join([line.strip() for line in lines if not line.startswith('>')])
        
        if not sequence:
            return jsonify({'success': False, 'error': 'No sequence found in file'}), 400
        
        return jsonify({'success': True, 'sequence': sequence})
        
    except Exception as e:
        return jsonify({'success': False, 'error': f'Error reading file: {str(e)}'}), 500


if __name__ == '__main__':
    print("Starting DNA Sequence Classifier Web Server...")
    print("Access the application at: http://localhost:5000")
    print("\nMake sure you have trained models in the models/ directory!")
    print("If not, run: python train_all.py\n")
    
    # Pre-load models on startup
    load_models()
    
    app.run(debug=True, host='0.0.0.0', port=5000)
