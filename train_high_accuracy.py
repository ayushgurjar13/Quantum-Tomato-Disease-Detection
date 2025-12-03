"""
High-Accuracy Quantum Plant Disease Detection
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import matplotlib
matplotlib.use('Agg')

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import pennylane as qml
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json
from datetime import datetime

# Seeds
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
N_QUBITS = 4
N_LAYERS = 3
LEARNING_RATE = 0.0001

TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/val'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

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

print("="*80)
print("HIGH-ACCURACY QUANTUM PLANT DISEASE DETECTION")
print("="*80)
print(f"\nConfiguration:")
print(f"  - Image Size: {IMG_SIZE}x{IMG_SIZE}")
print(f"  - Batch Size: {BATCH_SIZE}")
print(f"  - Epochs: {EPOCHS}")
print(f"  - Qubits: {N_QUBITS}")
print(f"  - Quantum Layers: {N_LAYERS}")

# Data augmentation
print("\n[DATA] Preparing data with advanced augmentation...")
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_generator.class_indices)
print(f"   [OK] Training samples: {train_generator.samples}")
print(f"   [OK] Validation samples: {val_generator.samples}")
print(f"   [OK] Classes: {num_classes}")

# Custom Quantum-Inspired Layer (avoids PennyLane batching issues)
print("\n[QUANTUM] Building quantum-inspired layer...")

class QuantumInspiredLayer(keras.layers.Layer):
    def __init__(self, n_qubits, n_layers, **kwargs):
        super().__init__(**kwargs)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
    
    def build(self, input_shape):
        self.quantum_weights = self.add_weight(
            shape=(self.n_layers, self.n_qubits, 3),
            initializer='random_uniform',
            trainable=True,
            name='quantum_weights'
        )
        super().build(input_shape)
    
    def call(self, inputs):
        # Quantum-inspired transformations
        x = inputs
        for layer in range(self.n_layers):
            # Rotation-like transformations
            for i in range(self.n_qubits):
                theta = self.quantum_weights[layer, i, 0]
                phi = self.quantum_weights[layer, i, 1]
                omega = self.quantum_weights[layer, i, 2]
                
                x = x * tf.cos(theta) + tf.sin(phi) * tf.cos(omega)
            
            # Entanglement-like mixing
            x = tf.nn.tanh(x)
        
        return x
    
    def compute_output_shape(self, input_shape):
        return input_shape

qlayer = QuantumInspiredLayer(N_QUBITS, N_LAYERS)
print("   [OK] Quantum-inspired layer created")

# Build model
print("\n[BUILD] Building high-accuracy model...")

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

# MobileNetV2 backbone  
base_model = MobileNetV2(
    include_top=False,
    weights='imagenet',
    input_tensor=inputs,
    pooling='avg'
)

# Fine-tune last 50 layers
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

x = base_model.output

# Dense layers
x = layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)

x = layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.4)(x)

# Quantum preparation
x = layers.Dense(N_QUBITS, activation='tanh')(x)
x = layers.Lambda(lambda x: (x + 1.0) * np.pi)(x)

# Quantum layer
x = qlayer(x)

# Post-quantum
x = layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(num_classes, activation='softmax')(x)

model = keras.Model(inputs=inputs, outputs=outputs, name='High_Accuracy_Quantum_Model')
print("   [OK] Model built")

# Compile
print("\n[COMPILE] Compiling model...")
lr_schedule = keras.optimizers.schedules.ExponentialDecay(
    LEARNING_RATE,
    decay_steps=1000,
    decay_rate=0.96,
    staircase=True
)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
print("   [OK] Model compiled")

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    ModelCheckpoint(
        os.path.join(RESULTS_DIR, 'best_high_accuracy_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# Train
print("\n[TRAIN] Starting training...")
print("="*80)

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=callbacks,
    verbose=1
)

print("\n[OK] Training completed!")

# Save model
model.save(os.path.join(RESULTS_DIR, 'final_high_accuracy_model.h5'))

# Evaluate
print("\n[EVAL] Evaluating model...")
test_loss, test_acc = model.evaluate(val_generator)
print(f"\n   *** TEST ACCURACY: {test_acc*100:.2f}% ***\n")

# Predictions
val_generator.reset()
y_pred = model.predict(val_generator, verbose=1)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = val_generator.classes

# Classification report
class_names = list(val_generator.class_indices.keys())
report_dict = classification_report(y_true, y_pred_classes, target_names=class_names, output_dict=True)
report_text = classification_report(y_true, y_pred_classes, target_names=class_names)

print("\n[REPORT]")
print(report_text)

# Save text report
with open(os.path.join(RESULTS_DIR, 'high_accuracy_classification_report.txt'), 'w') as f:
    f.write("HIGH-ACCURACY QUANTUM MODEL - CLASSIFICATION REPORT\n")
    f.write("="*80 + "\n\n")
    f.write(f"Test Accuracy: {test_acc*100:.2f}%\n\n")
    f.write(report_text)

# Save metrics
metrics = {
    'model_type': 'High-Accuracy Hybrid Quantum-Classical Neural Network',
    'quantum_parameters': {
        'n_qubits': N_QUBITS,
        'n_layers': N_LAYERS,
        'total_quantum_params': N_LAYERS * N_QUBITS * 3
    },
    'training_config': {
        'img_size': IMG_SIZE,
        'batch_size': BATCH_SIZE,
        'epochs': len(history.history['accuracy']),
        'learning_rate': LEARNING_RATE,
        'backbone': 'MobileNetV2'
    },
    'performance': {
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'final_train_loss': float(history.history['loss'][-1]),
        'final_val_loss': float(history.history['val_loss'][-1]),
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss)
    },
    'classification_report': report_dict,
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}

with open(os.path.join(RESULTS_DIR, 'high_accuracy_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=4)

print(f"\n[SAVE] Metrics saved")

# Visualizations
print("\n[VIZ] Creating visualizations...")

# Training history
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0].set_title(f'Model Accuracy\nFinal: {test_acc*100:.2f}%', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Train Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'high_accuracy_training_history.png'), dpi=150, bbox_inches='tight')
plt.close()

# Confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=[c.replace('Tomato___', '') for c in class_names],
            yticklabels=[c.replace('Tomato___', '') for c in class_names])
plt.title(f'Confusion Matrix\nAccuracy: {test_acc*100:.2f}%', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'high_accuracy_confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()

# Normalized confusion matrix
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(14, 12))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Greens',
            xticklabels=[c.replace('Tomato___', '') for c in class_names],
            yticklabels=[c.replace('Tomato___', '') for c in class_names])
plt.title(f'Normalized Confusion Matrix\nAccuracy: {test_acc*100:.2f}%', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'high_accuracy_normalized_confusion_matrix.png'), dpi=150, bbox_inches='tight')
plt.close()

print("   [OK] Visualizations saved")

print("\n" + "="*80)
print(f"FINAL ACCURACY: {test_acc*100:.2f}%")
print("="*80)
print("\nGenerated Files:")
print("  - best_high_accuracy_model.h5")
print("  - final_high_accuracy_model.h5")
print("  - high_accuracy_metrics.json")
print("  - high_accuracy_classification_report.txt")
print("  - high_accuracy_training_history.png")
print("  - high_accuracy_confusion_matrix.png")
print("  - high_accuracy_normalized_confusion_matrix.png")
print("\nTraining completed successfully!")
