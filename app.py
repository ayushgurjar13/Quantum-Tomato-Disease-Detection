"""
Tomato Disease Detection Web Application
Hybrid Quantum-Classical Neural Network
Built with Streamlit
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Page configuration
st.set_page_config(
    page_title="Quantum Tomato Disease Detection",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF6347;
        text-align: center;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 10px 0;
    }
    .disease-name {
        font-size: 2rem;
        color: #2E7D32;
        font-weight: bold;
    }
    .confidence-score {
        font-size: 1.5rem;
        color: #1976D2;
    }
    .info-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-size: 1.2rem;
        padding: 10px;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Disease classes
# Classes in alphabetical order (as used by flow_from_directory during training)
CLASSES = [
    'Tomato___Bacterial_spot',           # 0
    'Tomato___Early_blight',             # 1
    'Tomato___Late_blight',              # 2
    'Tomato___Leaf_Mold',                # 3
    'Tomato___Septoria_leaf_spot',       # 4
    'Tomato___Spider_mites Two-spotted_spider_mite',  # 5
    'Tomato___Target_Spot',              # 6
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',  # 7
    'Tomato___Tomato_mosaic_virus',      # 8
    'Tomato___healthy'                   # 9
]

# Disease information
DISEASE_INFO = {
    'Tomato___Bacterial_spot': {
        'severity': 'High',
        'pathogen': 'Bacteria (Xanthomonas spp.)',
        'symptoms': 'Dark brown spots with yellow halos on leaves, stems, and fruits',
        'treatment': 'Apply copper-based bactericides, remove infected plants, practice crop rotation',
        'prevention': 'Use disease-free seeds, avoid overhead irrigation, maintain plant spacing'
    },
    'Tomato___Early_blight': {
        'severity': 'Medium-High',
        'pathogen': 'Fungus (Alternaria solani)',
        'symptoms': 'Concentric ring patterns (target spots) on older leaves, brown lesions',
        'treatment': 'Apply fungicides (chlorothalonil, mancozeb), remove infected leaves',
        'prevention': 'Crop rotation, mulching, avoid leaf wetness, resistant varieties'
    },
    'Tomato___healthy': {
        'severity': 'None',
        'pathogen': 'N/A - Healthy Plant',
        'symptoms': 'Vibrant green leaves, no discoloration or lesions',
        'treatment': 'No treatment needed - Continue regular care',
        'prevention': 'Maintain good agricultural practices, regular monitoring'
    },
    'Tomato___Late_blight': {
        'severity': 'Very High',
        'pathogen': 'Fungus (Phytophthora infestans)',
        'symptoms': 'Water-soaked lesions, white fungal growth on undersides, rapid spread',
        'treatment': 'URGENT: Apply systemic fungicides immediately, destroy infected plants',
        'prevention': 'Use resistant varieties, avoid overhead watering, improve air circulation'
    },
    'Tomato___Leaf_Mold': {
        'severity': 'Medium',
        'pathogen': 'Fungus (Passalora fulva)',
        'symptoms': 'Yellow patches on upper leaf surface, olive-green to gray mold underneath',
        'treatment': 'Apply fungicides, improve ventilation, reduce humidity',
        'prevention': 'Use resistant varieties, ensure good air flow, avoid high humidity'
    },
    'Tomato___Septoria_leaf_spot': {
        'severity': 'Medium',
        'pathogen': 'Fungus (Septoria lycopersici)',
        'symptoms': 'Small circular spots with gray centers and dark borders',
        'treatment': 'Apply fungicides, remove infected lower leaves, mulch soil',
        'prevention': 'Crop rotation, avoid wetting foliage, use disease-free transplants'
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        'severity': 'Medium',
        'pathogen': 'Pest (Tetranychus urticae)',
        'symptoms': 'Stippling on leaves, bronzing, fine webbing, yellowing',
        'treatment': 'Apply miticides or insecticidal soap, spray water to dislodge mites',
        'prevention': 'Regular monitoring, encourage natural predators, avoid drought stress'
    },
    'Tomato___Target_Spot': {
        'severity': 'Medium-High',
        'pathogen': 'Fungus (Corynespora cassiicola)',
        'symptoms': 'Brown spots with concentric rings, similar to Early Blight',
        'treatment': 'Apply fungicides (azoxystrobin, chlorothalonil), remove debris',
        'prevention': 'Crop rotation, avoid leaf wetness, resistant varieties'
    },
    'Tomato___Tomato_mosaic_virus': {
        'severity': 'High',
        'pathogen': 'Virus (ToMV)',
        'symptoms': 'Mottled light and dark green patterns, leaf distortion, stunted growth',
        'treatment': 'No cure - Remove and destroy infected plants to prevent spread',
        'prevention': 'Use virus-free seeds, disinfect tools, control aphid vectors'
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        'severity': 'Very High',
        'pathogen': 'Virus (TYLCV) - transmitted by whiteflies',
        'symptoms': 'Severe upward leaf curling, yellowing, stunted plant growth',
        'treatment': 'No cure - Remove infected plants, control whitefly populations',
        'prevention': 'Use resistant varieties, install insect nets, control whiteflies'
    }
}

# Custom Quantum-Inspired Layer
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
        x = inputs
        for layer in range(self.n_layers):
            for i in range(self.n_qubits):
                theta = self.quantum_weights[layer, i, 0]
                phi = self.quantum_weights[layer, i, 1]
                omega = self.quantum_weights[layer, i, 2]
                x = x * tf.cos(theta) + tf.sin(phi) * tf.cos(omega)
            x = tf.nn.tanh(x)
        return x
    
    def compute_output_shape(self, input_shape):
        return input_shape

@st.cache_resource
def load_model():
    """Load the trained model"""
    model_path = r'C:\Users\ayush\Downloads\QMT\results\final_high_accuracy_model.h5'
    try:
        model = keras.models.load_model(
            model_path,
            custom_objects={'QuantumInspiredLayer': QuantumInspiredLayer}
        )
        return model, None
    except Exception as e:
        return None, str(e)

def preprocess_image(image):
    """Preprocess uploaded image for model prediction"""
    # Resize to 224x224 (model input size)
    img = image.resize((224, 224))
    # Convert to array
    img_array = np.array(img)
    # Normalize to [0, 1]
    img_array = img_array.astype('float32') / 255.0
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_disease(model, image):
    """Make prediction on the image"""
    processed_img = preprocess_image(image)
    predictions = model.predict(processed_img, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx] * 100
    predicted_class = CLASSES[predicted_class_idx]
    
    # Get top 3 predictions
    top_3_idx = np.argsort(predictions[0])[-3:][::-1]
    top_3_predictions = [
        (CLASSES[idx], predictions[0][idx] * 100) 
        for idx in top_3_idx
    ]
    
    return predicted_class, confidence, top_3_predictions, predictions[0]

def plot_predictions(predictions, classes):
    """Create bar plot of prediction probabilities"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort predictions
    sorted_indices = np.argsort(predictions)[::-1]
    sorted_preds = predictions[sorted_indices] * 100
    sorted_classes = [classes[i].replace('Tomato___', '') for i in sorted_indices]
    
    # Create color map
    colors = ['#2E7D32' if i == 0 else '#4CAF50' if i == 1 else '#81C784' if i == 2 else '#C8E6C9' 
              for i in range(len(sorted_preds))]
    
    bars = ax.barh(sorted_classes, sorted_preds, color=colors)
    ax.set_xlabel('Confidence (%)', fontsize=12, fontweight='bold')
    ax.set_title('Disease Prediction Probabilities', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 100)
    
    # Add percentage labels
    for i, (bar, pred) in enumerate(zip(bars, sorted_preds)):
        ax.text(pred + 1, bar.get_y() + bar.get_height()/2, 
                f'{pred:.2f}%', va='center', fontsize=9)
    
    plt.tight_layout()
    return fig

def get_severity_color(severity):
    """Get color based on severity level"""
    colors = {
        'None': '#4CAF50',
        'Low': '#8BC34A',
        'Medium': '#FFC107',
        'Medium-High': '#FF9800',
        'High': '#FF5722',
        'Very High': '#D32F2F'
    }
    return colors.get(severity, '#757575')

# Main App
def main():
    # Header
    st.markdown('<p class="main-header">🍅 Quantum-Enhanced Tomato Disease Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Hybrid Quantum-Classical Neural Network </p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/tomato.png", width=100)
        st.title("About")
        st.info("""
        This application uses a **Hybrid Quantum-Classical Neural Network** 
        to detect diseases in tomato plants**.
        
        **Technology Stack:**
        - MobileNetV2 (Feature Extraction)
        - Quantum-Inspired Layer (4 qubits, 3 layers)
        - TensorFlow/Keras
        - Streamlit
        
        **Supported Diseases:** 10 classes
        """)
        
    
        
        st.markdown("---")
        st.caption("Developed at BML Munjal University")
    
    # Load model
    model, error = load_model()
    
    if error:
        st.error(f"❌ Error loading model: {error}")
        st.info("Please ensure the model file exists at: C:\\Users\\ayush\\Downloads\\QMT\\results\\final_high_accuracy_model.h5")
        return
    
    st.success("✅ Model loaded successfully!")
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Tomato Leaf Image")
        uploaded_file = st.file_uploader(
            "Choose an image (JPG, JPEG, PNG)",
            type=['png', 'jpg', 'jpeg', 'JPG', 'JPEG', 'PNG'],
            help="Upload a clear image of a tomato leaf for disease detection"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Image', use_container_width=True)
            
            # Predict button
            if st.button("🔍 Analyze Disease", key="predict_btn"):
                with st.spinner("Analyzing image with quantum-enhanced model..."):
                    # Make prediction
                    predicted_class, confidence, top_3, all_predictions = predict_disease(model, image)
                    
                    # Store in session state
                    st.session_state.prediction = predicted_class
                    st.session_state.confidence = confidence
                    st.session_state.top_3 = top_3
                    st.session_state.all_predictions = all_predictions
    
    with col2:
        st.subheader("📊 Prediction Results")
        
        if hasattr(st.session_state, 'prediction'):
            predicted_class = st.session_state.prediction
            confidence = st.session_state.confidence
            top_3 = st.session_state.top_3
            all_predictions = st.session_state.all_predictions
            
            # Display main prediction
            disease_name = predicted_class.replace('Tomato___', '').replace('_', ' ')
            
            st.markdown(f"""
            <div class="prediction-box">
                <div class="disease-name">🔬 Detected: {disease_name}</div>
                <div class="confidence-score">Confidence: {confidence:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Severity indicator
            info = DISEASE_INFO[predicted_class]
            severity_color = get_severity_color(info['severity'])
            
            st.markdown(f"""
            <div style="background-color: {severity_color}; padding: 10px; border-radius: 5px; color: white; text-align: center; margin: 10px 0;">
                <strong>Severity Level: {info['severity']}</strong>
            </div>
            """, unsafe_allow_html=True)
            
            # Top 3 predictions
            st.markdown("### 🏆 Top 3 Predictions")
            for i, (disease, conf) in enumerate(top_3, 1):
                disease_display = disease.replace('Tomato___', '').replace('_', ' ')
                st.write(f"{i}. **{disease_display}** - {conf:.2f}%")
            
            # Detailed information
            st.markdown("---")
            st.markdown("### 📋 Disease Information")
            
            tab1, tab2, tab3, tab4 = st.tabs(["🦠 Pathogen", "🔍 Symptoms", "💊 Treatment", "🛡️ Prevention"])
            
            with tab1:
                st.write(f"**Type:** {info['pathogen']}")
            
            with tab2:
                st.write(info['symptoms'])
            
            with tab3:
                st.warning(info['treatment'])
            
            with tab4:
                st.info(info['prevention'])
            
            # Probability chart
            st.markdown("---")
            st.markdown("### 📈 All Class Probabilities")
            fig = plot_predictions(all_predictions, CLASSES)
            st.pyplot(fig)
            
            # Download results
            st.markdown("---")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_text = f"""
TOMATO DISEASE DETECTION REPORT
Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

PREDICTION RESULTS:
-------------------
Detected Disease: {disease_name}
Confidence: {confidence:.2f}%
Severity: {info['severity']}

PATHOGEN INFORMATION:
--------------------
{info['pathogen']}

SYMPTOMS:
---------
{info['symptoms']}

RECOMMENDED TREATMENT:
---------------------
{info['treatment']}

PREVENTION MEASURES:
-------------------
{info['prevention']}

TOP 3 PREDICTIONS:
-----------------
{chr(10).join([f"{i}. {d.replace('Tomato___', '').replace('_', ' ')}: {c:.2f}%" for i, (d, c) in enumerate(top_3, 1)])}

---
Model: Hybrid Quantum-Classical Neural Network
            """
            
            st.download_button(
                label="📥 Download Report",
                data=result_text,
                file_name=f"disease_report_{timestamp}.txt",
                mime="text/plain"
            )
        else:
            st.info("👆 Upload an image and click 'Analyze Disease' to see results")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 20px;">
        <p><strong>Hybrid Quantum-Classical Neural Network for Plant Disease Detection</strong></p>
        <p>BML Munjal University | Quantum Machine Learning Research</p>
        <p>Model Performance: | 4 Qubits | 3 Quantum Layers</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
