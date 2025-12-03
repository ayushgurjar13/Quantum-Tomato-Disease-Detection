"""
Quantum-Based Plant Disease Detection System
Using Hybrid Quantum-Classical Neural Networks for Tomato Disease Classification

This implementation uses:
- PennyLane for quantum circuit construction
- TensorFlow/Keras for classical neural network layers
- Quantum feature maps for data encoding
- Variational quantum circuits for learning
"""

import os
import numpy as np

# Set matplotlib to use non-interactive backend BEFORE importing pyplot
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

# Quantum computing libraries
import pennylane as qml
from pennylane import numpy as pnp

# Machine learning libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Utilities
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
from PIL import Image

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = 224  # Increased for better feature extraction
BATCH_SIZE = 32  # Larger batch for more stable gradients
EPOCHS = 100  # More epochs for better convergence
N_QUBITS = 8  # More qubits for higher expressivity
N_LAYERS = 4  # Deeper quantum circuit
LEARNING_RATE = 0.0001  # Lower learning rate for fine-tuning

# Dataset paths
TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/val'
RESULTS_DIR = 'results'

# Create results directory if it doesn't exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# Disease classes
CLASSES = [
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___healthy',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus'
]

print("=" * 80)
print("QUANTUM-BASED PLANT DISEASE DETECTION SYSTEM")
print("=" * 80)
print(f"\n[CONFIG] Configuration:")
print(f"   - Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"   - Batch Size: {BATCH_SIZE}")
print(f"   - Epochs: {EPOCHS}")
print(f"   - Qubits: {N_QUBITS}")
print(f"   - Quantum Layers: {N_LAYERS}")
print(f"   - Number of Classes: {len(CLASSES)}")
print(f"   - Results Directory: {RESULTS_DIR}")


class QuantumCircuitVisualizer:
    """Class to visualize and save quantum circuits"""
    
    @staticmethod
    def create_quantum_circuit_diagram():
        """Create and save quantum circuit diagram"""
        print("\n[QUANTUM] Creating Quantum Circuit Diagram...")
        
        # Create a quantum device
        dev = qml.device('default.qubit', wires=N_QUBITS)
        
        @qml.qnode(dev)
        def circuit(inputs, weights):
            # Data encoding layer (Angle Encoding)
            for i in range(N_QUBITS):
                qml.RY(inputs[i], wires=i)
            
            # Variational quantum layers
            for layer in range(N_LAYERS):
                # Rotation gates
                for i in range(N_QUBITS):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)
                
                # Entangling gates (CNOT chain)
                for i in range(N_QUBITS - 1):
                    qml.CNOT(wires=[i, i + 1])
                
                # Additional entanglement
                if N_QUBITS > 2:
                    qml.CNOT(wires=[N_QUBITS - 1, 0])
            
            # Measurement
            return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
        
        # Sample inputs and weights
        inputs = np.random.random(N_QUBITS) * np.pi
        weights = np.random.random((N_LAYERS, N_QUBITS, 2)) * np.pi
        
        # Draw the circuit
        fig, ax = qml.draw_mpl(circuit)(inputs, weights)
        plt.tight_layout()
        
        # Save circuit diagram
        circuit_path = os.path.join(RESULTS_DIR, 'quantum_circuit_diagram.png')
        plt.savefig(circuit_path, dpi=300, bbox_inches='tight')
        print(f"   [OK] Quantum circuit diagram saved: {circuit_path}")
        plt.close()
        
        # Create a detailed explanation diagram
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.axis('off')
        
        explanation = f"""
        QUANTUM CIRCUIT ARCHITECTURE
        ════════════════════════════════════════════════════════════
        
        1. DATA ENCODING LAYER (Angle Encoding)
           • Input features encoded as rotation angles
           • RY gates applied to each qubit
           • Maps classical data to quantum state
        
        2. VARIATIONAL QUANTUM LAYERS (x{N_LAYERS})
           • Parametrized rotation gates (RY, RZ)
           • CNOT gates for qubit entanglement
           • Trainable parameters optimized during learning
        
        3. MEASUREMENT LAYER
           • Pauli-Z expectation values measured
           • {N_QUBITS} measurement outputs
           • Quantum → Classical information conversion
        
        QUANTUM PROPERTIES UTILIZED:
        * Superposition: Qubits in multiple states simultaneously
        * Entanglement: Correlated quantum states between qubits
        * Interference: Quantum amplitudes for pattern recognition
        
        CIRCUIT PARAMETERS:
        • Number of Qubits: {N_QUBITS}
        • Variational Layers: {N_LAYERS}
        • Total Parameters: {N_LAYERS * N_QUBITS * 2}
        • Gate Types: RY, RZ, CNOT
        """
        
        ax.text(0.05, 0.95, explanation, transform=ax.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        explanation_path = os.path.join(RESULTS_DIR, 'quantum_circuit_explanation.png')
        plt.savefig(explanation_path, dpi=300, bbox_inches='tight')
        print(f"   [OK] Circuit explanation saved: {explanation_path}")
        plt.close()
        
        return circuit


class QuantumLayer(keras.layers.Layer):
    """Custom Keras layer implementing a variational quantum circuit"""
    
    def __init__(self, n_qubits, n_layers, **kwargs):
        super(QuantumLayer, self).__init__(**kwargs)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Create quantum device
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        # Calculate weight shapes for the quantum circuit
        self.weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        
    def build(self, input_shape):
        # Dense layer to map input features to n_qubits
        self.dense_input = layers.Dense(self.n_qubits, activation='tanh', name='quantum_input_dense')
        self.dense_input.build(input_shape)
        
        # Initialize quantum circuit weights
        self.quantum_weights = self.add_weight(
            name='quantum_circuit_weights',
            shape=(self.n_layers, self.n_qubits, 3),
            initializer=tf.random_uniform_initializer(0, 2 * np.pi),
            trainable=True
        )
        
        super().build(input_shape)
    
    @tf.function
    def call(self, inputs):
        # Map inputs to quantum dimension
        features = self.dense_input(inputs)
        
        # Scale features to [0, 2π] for quantum encoding
        features = (features + 1.0) * np.pi
        
        # Define quantum circuit
        @qml.qnode(self.dev, interface='tf', diff_method='backprop')
        def quantum_circuit(inputs_single, weights):
            # Data encoding - Angle embedding
            for i in range(self.n_qubits):
                qml.RY(inputs_single[i], wires=i)
            
            # Variational quantum layers
            for layer_idx in range(self.n_layers):
                # Rotation layer
                for qubit in range(self.n_qubits):
                    qml.Rot(weights[layer_idx, qubit, 0],
                           weights[layer_idx, qubit, 1],
                           weights[layer_idx, qubit, 2],
                           wires=qubit)
                
                # Entanglement layer - circular entanglement
                for qubit in range(self.n_qubits):
                    qml.CNOT(wires=[qubit, (qubit + 1) % self.n_qubits])
            
            # Measurement - Pauli-Z expectation values
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
        
        # Process batch: Apply quantum circuit to each sample
        def process_batch(features_batch, weights):
            batch_size = tf.shape(features_batch)[0]
            
            # Initialize output tensor
            outputs = tf.TensorArray(dtype=tf.float32, size=batch_size, dynamic_size=False)
            
            for i in tf.range(batch_size):
                # Get single sample
                sample = features_batch[i]
                
                # Execute quantum circuit
                result = quantum_circuit(sample, weights)
                
                # Convert list to tensor
                result_tensor = tf.convert_to_tensor(result, dtype=tf.float32)
                outputs = outputs.write(i, result_tensor)
            
            # Stack results
            return outputs.stack()
        
        # Execute quantum processing
        quantum_output = process_batch(features, self.quantum_weights)
        
        return quantum_output
    
    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.n_qubits)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'n_qubits': self.n_qubits,
            'n_layers': self.n_layers
        })
        return config


def build_hybrid_quantum_model(input_shape, num_classes):
    """
    Build hybrid quantum-classical neural network
    
    Architecture:
    1. Classical feature extraction (MobileNetV2 backbone)
    2. Quantum processing layer
    3. Classical classification head
    """
    print("\n[BUILD] Building Hybrid Quantum-Classical Model...")
    
    # Input layer
    inputs = keras.Input(shape=input_shape)
    
    # Classical feature extraction using pre-trained CNN
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    # Fine-tune the top layers of MobileNetV2
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    # Extract features
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Enhanced dense layers for feature processing
    x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001), name='classical_dense_1')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001), name='classical_dense_2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(64, activation='relu', name='classical_dense_3')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    # Quantum processing layer
    print("   [QUANTUM] Adding Quantum Layer...")
    x = QuantumLayer(n_qubits=N_QUBITS, n_layers=N_LAYERS, name='quantum_layer')(x)
    
    # Enhanced classification head after quantum layer
    x = layers.Dense(64, activation='relu', name='classical_dense_4')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(32, activation='relu', name='classical_dense_5')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    # Create model
    model = keras.Model(inputs=inputs, outputs=outputs, name='Quantum_Plant_Disease_Classifier')
    
    print("   [OK] Model architecture created")
    print(f"\n📋 Model Summary:")
    model.summary()
    
    return model


def prepare_data():
    """Prepare training and validation datasets"""
    print("\n[DATA] Preparing Dataset...")
    
    # Advanced data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=40,
        width_shift_range=0.3,
        height_shift_range=0.3,
        shear_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.3,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Only rescaling for validation
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )
    
    # Load validation data
    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"   [OK] Training samples: {train_generator.samples}")
    print(f"   [OK] Validation samples: {val_generator.samples}")
    print(f"   [OK] Classes: {len(train_generator.class_indices)}")
    
    # Calculate class weights to handle any imbalance
    from sklearn.utils.class_weight import compute_class_weight
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"   [OK] Class weights computed for balanced training")
    
    return train_generator, val_generator, class_weight_dict


def plot_training_history(history):
    """Plot and save training history"""
    print("\n[PLOT] Generating Training Graphs...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy plot
    axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy', marker='o')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
    axes[0, 0].set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[0, 1].plot(history.history['loss'], label='Training Loss', marker='o')
    axes[0, 1].plot(history.history['val_loss'], label='Validation Loss', marker='s')
    axes[0, 1].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate plot (if available)
    if 'lr' in history.history:
        axes[1, 0].plot(history.history['lr'], marker='o', color='green')
        axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Performance comparison
    epochs = range(1, len(history.history['accuracy']) + 1)
    axes[1, 1].plot(epochs, history.history['accuracy'], label='Train Acc', marker='o')
    axes[1, 1].plot(epochs, history.history['val_accuracy'], label='Val Acc', marker='s')
    axes[1, 1].fill_between(epochs, history.history['accuracy'], 
                            history.history['val_accuracy'], alpha=0.2)
    axes[1, 1].set_title('Training vs Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    history_path = os.path.join(RESULTS_DIR, 'training_history.png')
    plt.savefig(history_path, dpi=300, bbox_inches='tight')
    print(f"   [OK] Training history saved: {history_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot and save confusion matrix"""
    print("\n[PLOT] Generating Confusion Matrix...")
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[c.replace('Tomato___', '') for c in class_names],
                yticklabels=[c.replace('Tomato___', '') for c in class_names],
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - Quantum Disease Classifier', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"   [OK] Confusion matrix saved: {cm_path}")
    plt.close()
    
    # Normalized confusion matrix
    plt.figure(figsize=(14, 12))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=[c.replace('Tomato___', '') for c in class_names],
                yticklabels=[c.replace('Tomato___', '') for c in class_names],
                cbar_kws={'label': 'Percentage'})
    plt.title('Normalized Confusion Matrix - Quantum Disease Classifier', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_norm_path = os.path.join(RESULTS_DIR, 'confusion_matrix_normalized.png')
    plt.savefig(cm_norm_path, dpi=300, bbox_inches='tight')
    print(f"   [OK] Normalized confusion matrix saved: {cm_norm_path}")
    plt.close()


def plot_classification_report(y_true, y_pred, class_names):
    """Create and save classification report visualization"""
    print("\n[PLOT] Generating Classification Report...")
    
    # Generate classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    # Extract metrics
    metrics_df = pd.DataFrame(report).transpose()
    metrics_df = metrics_df.drop(['accuracy', 'macro avg', 'weighted avg'])
    
    # Shorten class names
    metrics_df.index = [name.replace('Tomato___', '') for name in metrics_df.index]
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    
    # Precision
    axes[0].barh(metrics_df.index, metrics_df['precision'], color='skyblue')
    axes[0].set_xlabel('Precision', fontsize=12)
    axes[0].set_title('Precision by Class', fontsize=14, fontweight='bold')
    axes[0].set_xlim(0, 1)
    axes[0].grid(axis='x', alpha=0.3)
    
    # Recall
    axes[1].barh(metrics_df.index, metrics_df['recall'], color='lightcoral')
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_title('Recall by Class', fontsize=14, fontweight='bold')
    axes[1].set_xlim(0, 1)
    axes[1].grid(axis='x', alpha=0.3)
    
    # F1-Score
    axes[2].barh(metrics_df.index, metrics_df['f1-score'], color='lightgreen')
    axes[2].set_xlabel('F1-Score', fontsize=12)
    axes[2].set_title('F1-Score by Class', fontsize=14, fontweight='bold')
    axes[2].set_xlim(0, 1)
    axes[2].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    report_path = os.path.join(RESULTS_DIR, 'classification_report.png')
    plt.savefig(report_path, dpi=300, bbox_inches='tight')
    print(f"   [OK] Classification report saved: {report_path}")
    plt.close()
    
    # Save text report
    text_report = classification_report(y_true, y_pred, target_names=class_names)
    report_txt_path = os.path.join(RESULTS_DIR, 'classification_report.txt')
    with open(report_txt_path, 'w') as f:
        f.write("QUANTUM-BASED PLANT DISEASE DETECTION\n")
        f.write("=" * 80 + "\n\n")
        f.write(text_report)
    print(f"   [OK] Text report saved: {report_txt_path}")


def create_sample_predictions(model, val_generator, class_names, num_samples=16):
    """Create visualization of sample predictions"""
    print("\n[PLOT] Generating Sample Predictions...")
    
    # Get a batch of validation images
    x_batch, y_batch = next(val_generator)
    x_batch = x_batch[:num_samples]
    y_batch = y_batch[:num_samples]
    
    # Make predictions
    predictions = model.predict(x_batch, verbose=0)
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_batch, axis=1)
    
    # Plot
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes = axes.ravel()
    
    for i in range(num_samples):
        axes[i].imshow(x_batch[i])
        
        true_label = class_names[true_classes[i]].replace('Tomato___', '')
        pred_label = class_names[pred_classes[i]].replace('Tomato___', '')
        confidence = predictions[i][pred_classes[i]] * 100
        
        color = 'green' if pred_classes[i] == true_classes[i] else 'red'
        
        axes[i].set_title(
            f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%',
            fontsize=9, color=color, fontweight='bold'
        )
        axes[i].axis('off')
    
    plt.suptitle('Sample Predictions - Quantum Classifier', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    samples_path = os.path.join(RESULTS_DIR, 'sample_predictions.png')
    plt.savefig(samples_path, dpi=300, bbox_inches='tight')
    print(f"   [OK] Sample predictions saved: {samples_path}")
    plt.close()


def save_model_metrics(history, y_true, y_pred, class_names):
    """Save detailed metrics to JSON"""
    print("\n[SAVE] Saving Model Metrics...")
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    metrics = {
        'model_type': 'Hybrid Quantum-Classical Neural Network',
        'quantum_parameters': {
            'n_qubits': N_QUBITS,
            'n_layers': N_LAYERS,
            'total_quantum_params': N_LAYERS * N_QUBITS * 2
        },
        'training_config': {
            'img_size': IMG_SIZE,
            'batch_size': BATCH_SIZE,
            'epochs': len(history.history['accuracy']),
            'learning_rate': LEARNING_RATE
        },
        'performance': {
            'final_train_accuracy': float(history.history['accuracy'][-1]),
            'final_val_accuracy': float(history.history['val_accuracy'][-1]),
            'final_train_loss': float(history.history['loss'][-1]),
            'final_val_loss': float(history.history['val_loss'][-1]),
            'test_accuracy': float(accuracy),
        },
        'classification_report': report,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    metrics_path = os.path.join(RESULTS_DIR, 'model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"   [OK] Metrics saved: {metrics_path}")


def create_architecture_diagram():
    """Create a visual representation of the model architecture"""
    print("\n[BUILD] Creating Architecture Diagram...")
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis('off')
    
    architecture_text = """
    HYBRID QUANTUM-CLASSICAL NEURAL NETWORK ARCHITECTURE
    ═══════════════════════════════════════════════════════════════════════
    
    INPUT LAYER
    ├─ Image Size: 224 x 224 x 3 (RGB)
    └─ Normalization: [0, 1]
    
          ↓
    
    CLASSICAL FEATURE EXTRACTION (Fine-tuned MobileNetV2)
    ├─ Transfer Learning from ImageNet
    ├─ Top 30 layers fine-tuned for plant diseases
    ├─ Global Average Pooling
    └─ Output: 1280-dimensional feature vector
    
          ↓
    
    ENHANCED CLASSICAL DENSE LAYERS
    ├─ Dense(256) + ReLU + L2(0.001) + BatchNorm + Dropout(0.4)
    ├─ Dense(128) + ReLU + L2(0.001) + BatchNorm + Dropout(0.3)
    ├─ Dense(64) + ReLU + BatchNorm + Dropout(0.2)
    └─ Feature compression for quantum processing
    
          ↓
    
    ╔═══════════════════════════════════════════════════════════╗
    ║    ADVANCED QUANTUM PROCESSING LAYER (PennyLane)          ║
    ╠═══════════════════════════════════════════════════════════╣
    ║  ┌─────────────────────────────────────────────────┐     ║
    ║  │  1. Angle Encoding (Classical → Quantum)        │     ║
    ║  │     • 8 Qubits for higher expressivity          │     ║
    ║  │     • RY gates for data embedding               │     ║
    ║  │     • Maps features to quantum state            │     ║
    ║  └─────────────────────────────────────────────────┘     ║
    ║                      ↓                                    ║
    ║  ┌─────────────────────────────────────────────────┐     ║
    ║  │  2. Variational Quantum Circuit (4 layers)      │     ║
    ║  │     • Rot gates (3 params: φ, θ, ω)            │     ║
    ║  │     • Circular CNOT entanglement pattern        │     ║
    ║  │     • 96 trainable quantum parameters           │     ║
    ║  └─────────────────────────────────────────────────┘     ║
    ║                      ↓                                    ║
    ║  ┌─────────────────────────────────────────────────┐     ║
    ║  │  3. Measurement (Quantum → Classical)           │     ║
    ║  │     • Pauli-Z expectation values                │     ║
    ║  │     • 8 quantum measurements                    │     ║
    ║  └─────────────────────────────────────────────────┘     ║
    ╚═══════════════════════════════════════════════════════════╝
    
          ↓
    
    DEEP CLASSIFICATION HEAD
    ├─ Dense(64) + ReLU + BatchNorm + Dropout(0.3)
    ├─ Dense(32) + ReLU + BatchNorm + Dropout(0.2)
    └─ Dense(10) + Softmax (with label smoothing)
    
          ↓
    
    OUTPUT LAYER
    └─ 10 Disease Classes (Softmax Probabilities)
    
    
    ADVANCED OPTIMIZATIONS:
    ✓ Fine-tuned MobileNetV2 (top 30 layers)
    ✓ 8 qubits with 4-layer variational circuit
    ✓ Advanced data augmentation (rotation, flip, zoom, brightness)
    ✓ AdamW optimizer with weight decay
    ✓ Label smoothing (0.1) for better generalization
    ✓ Class weights for balanced learning
    ✓ Learning rate warmup & ReduceLROnPlateau
    ✓ L2 regularization in dense layers
    
    QUANTUM ADVANTAGES:
    * Exponential state space (2^8 = 256 dimensions)
    * Quantum entanglement for feature correlation
    * Quantum interference for pattern recognition
    * 96 quantum parameters for high expressivity
    
    TOTAL PARAMETERS: ~2.8M (Classical) + {total_q_params} (Quantum)
    """.format(total_q_params=N_LAYERS * N_QUBITS * 3)
    
    ax.text(0.05, 0.98, architecture_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    arch_path = os.path.join(RESULTS_DIR, 'model_architecture.png')
    # Save using figure's canvas directly to avoid PIL issues
    fig.savefig(arch_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"   [OK] Architecture diagram saved: {arch_path}")
    plt.close(fig)


def main():
    """Main training pipeline"""
    
    # Step 1: Create quantum circuit visualizations
    visualizer = QuantumCircuitVisualizer()
    visualizer.create_quantum_circuit_diagram()
    
    # Step 2: Create architecture diagram
    create_architecture_diagram()
    
    # Step 3: Prepare data
    train_gen, val_gen, class_weights = prepare_data()
    
    # Step 4: Build model
    model = build_hybrid_quantum_model(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        num_classes=len(CLASSES)
    )
    
    # Step 5: Compile model with advanced optimizer
    print("\n[COMPILE] Compiling Model with Advanced Optimizer...")
    
    # Use AdamW optimizer with weight decay for better generalization
    optimizer = keras.optimizers.AdamW(
        learning_rate=LEARNING_RATE,
        weight_decay=0.0001
    )
    
    # Compile with label smoothing to prevent overconfidence
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    print("   [OK] Model compiled with AdamW optimizer and label smoothing")
    
    # Step 6: Setup advanced callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,  # More patience for better convergence
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,  # More aggressive LR reduction
            patience=5,
            min_lr=1e-8,
            verbose=1
        ),
        ModelCheckpoint(
            os.path.join(RESULTS_DIR, 'best_quantum_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        # Add learning rate warmup callback
        keras.callbacks.LearningRateScheduler(
            lambda epoch: LEARNING_RATE * min(1.0, (epoch + 1) / 5),  # Warmup for 5 epochs
            verbose=0
        )
    ]
    
    # Step 7: Train model with class weights
    print("\n[TRAIN] Starting Training...")
    print("=" * 80)
    
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        class_weight=class_weights,  # Use class weights for balanced learning
        verbose=1
    )
    
    print("\n[OK] Training Completed!")
    
    # Step 8: Evaluate model
    print("\n[EVAL] Evaluating Model...")
    
    # Get predictions
    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes
    
    # Get class names
    class_names = [CLASSES[i] for i in range(len(CLASSES))]
    
    # Step 9: Generate all visualizations
    plot_training_history(history)
    plot_confusion_matrix(y_true, y_pred, class_names)
    plot_classification_report(y_true, y_pred, class_names)
    create_sample_predictions(model, val_gen, class_names)
    save_model_metrics(history, y_true, y_pred, class_names)
    
    # Step 10: Print final results
    accuracy = accuracy_score(y_true, y_pred)
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"\n[RESULT] Test Accuracy: {accuracy * 100:.2f}%")
    print(f"[OUTPUT] All results saved in: {RESULTS_DIR}/")
    print("\nGenerated Files:")
    print("   • quantum_circuit_diagram.png")
    print("   • quantum_circuit_explanation.png")
    print("   • model_architecture.png")
    print("   • training_history.png")
    print("   • confusion_matrix.png")
    print("   • confusion_matrix_normalized.png")
    print("   • classification_report.png")
    print("   • classification_report.txt")
    print("   • sample_predictions.png")
    print("   • model_metrics.json")
    print("   • best_quantum_model.h5")
    
    print("\n" + "=" * 80)
    print("[OK] Quantum-Based Plant Disease Detection - Complete!")
    print("=" * 80)
    
    # Save final model
    model.save(os.path.join(RESULTS_DIR, 'final_quantum_model.h5'))
    print(f"\n[SAVE] Final model saved: {os.path.join(RESULTS_DIR, 'final_quantum_model.h5')}")


if __name__ == "__main__":
    main()
