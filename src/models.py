"""
Model architectures for DNA sequence classification.
Contains CNN and CNN-BiLSTM implementations.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.regularizers import l2


def create_cnn_model(input_shape=(1000, 4), num_classes=6):
    """
    Create a CNN model for DNA sequence classification.
    
    Architecture:
    - Conv1D layers to capture local DNA motifs
    - MaxPooling to reduce dimensionality
    - GlobalMaxPooling to aggregate features
    - Dense layers for classification
    
    Args:
        input_shape: Shape of input (max_length, 4 for one-hot)
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # First convolutional block - capture 8bp motifs
        layers.Conv1D(128, kernel_size=8, activation='relu', padding='same', 
                     kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.3),
        
        # Second convolutional block
        layers.Conv1D(128, kernel_size=8, activation='relu', padding='same',
                     kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.3),
        
        # Third convolutional block - finer patterns
        layers.Conv1D(64, kernel_size=4, activation='relu', padding='same',
                     kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Global pooling to aggregate all features
        layers.GlobalMaxPooling1D(),
        
        # Dense layers for classification
        layers.Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ], name='DNA_CNN')
    
    return model


def create_cnn_bilstm_model(input_shape=(1000, 4), num_classes=6):
    """
    Create a hybrid CNN-BiLSTM model for DNA sequence classification.
    
    Architecture:
    - CNN layers to extract local patterns/motifs
    - BiLSTM to model long-range dependencies
    - Dense layers for classification
    
    Args:
        input_shape: Shape of input (max_length, 4 for one-hot)
        num_classes: Number of output classes
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Convolutional blocks to extract local features
        layers.Conv1D(128, kernel_size=8, activation='relu', padding='same',
                     kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.3),
        
        layers.Conv1D(64, kernel_size=8, activation='relu', padding='same',
                     kernel_regularizer=l2(0.001)),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=4),
        layers.Dropout(0.3),
        
        # Bidirectional LSTM to capture long-range dependencies
        layers.Bidirectional(
            layers.LSTM(64, return_sequences=False, 
                       recurrent_dropout=0.3,
                       kernel_regularizer=l2(0.001))
        ),
        layers.Dropout(0.4),
        
        # Dense layers for classification
        layers.Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ], name='DNA_CNN_BiLSTM')
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile a model with standard settings.
    
    Args:
        model: Keras model to compile
        learning_rate: Learning rate for Adam optimizer
    
    Returns:
        Compiled model
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    return model


def get_callbacks(model_path, patience=10):
    """
    Create training callbacks.
    
    Args:
        model_path: Path to save best model
        patience: Early stopping patience
    
    Returns:
        List of callbacks
    """
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    return callbacks


if __name__ == '__main__':
    # Test model creation
    print("=" * 80)
    print("TESTING MODEL ARCHITECTURES")
    print("=" * 80)
    
    # Create and display CNN model
    print("\nCNN Model:")
    print("-" * 80)
    cnn_model = create_cnn_model()
    cnn_model = compile_model(cnn_model)
    cnn_model.summary()
    
    print(f"\nTotal parameters: {cnn_model.count_params():,}")
    
    # Create and display CNN-BiLSTM model
    print("\n" + "=" * 80)
    print("CNN-BiLSTM Model:")
    print("-" * 80)
    cnn_bilstm_model = create_cnn_bilstm_model()
    cnn_bilstm_model = compile_model(cnn_bilstm_model)
    cnn_bilstm_model.summary()
    
    print(f"\nTotal parameters: {cnn_bilstm_model.count_params():,}")
    
    print("\n" + "=" * 80)
    print("MODEL ARCHITECTURE TEST COMPLETE")
    print("=" * 80)
