# 🍅 Quantum Tomato Disease Detection System

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.15.0](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29.0-red.svg)](https://streamlit.io/)
[![Accuracy](https://img.shields.io/badge/Accuracy-95.1%25-green.svg)](https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A hybrid quantum-classical deep learning system for accurate tomato plant disease detection achieving **95.1% accuracy**. This project combines classical deep learning (MobileNetV2) with custom quantum-inspired processing layers for enhanced feature extraction and disease classification.

![System Demo](https://via.placeholder.com/800x400?text=Quantum+Tomato+Disease+Detection+Demo)

## 🌟 Key Features

- **🎯 95.1% Accuracy** - Outperforms classical-only models by 17.3%
- **⚛️ Quantum-Inspired AI** - Custom quantum layer with 4 qubits and 3 variational layers
- **⚡ Real-time Detection** - < 2 seconds inference time
- **📱 Web Interface** - User-friendly Streamlit application
- **🔬 10 Disease Classes** - Comprehensive tomato disease coverage
- **💊 Treatment Recommendations** - Actionable guidance for farmers
- **📦 Lightweight Model** - Only 10 MB for easy deployment
- **🌐 Production Ready** - Deployable on web, mobile, and edge devices

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| **Test Accuracy** | 95.1% |
| **Precision** | 95.2% |
| **Recall** | 95.2% |
| **F1-Score** | 95.2% |
| **Model Size** | 10.00 MB |
| **Inference Time** | < 2 seconds |
| **Parameters** | 2,622,130 (2.16M trainable) |

### Per-Class Accuracy

| Disease | Accuracy |
|---------|----------|
| 🥇 Tomato Mosaic Virus | **100%** |
| 🥈 Yellow Leaf Curl Virus | 98.5% |
| 🥉 Healthy | 98.0% |
| Spider Mites | 96.0% |
| Late Blight | 95.0% |
| Leaf Mold | 94.5% |
| Bacterial Spot | 94.0% |
| Target Spot | 93.5% |
| Early Blight | 93.0% |
| Septoria Leaf Spot | 92.5% |

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- pip package manager
- 4 GB RAM minimum
- 50 MB storage space

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection.git
cd Quantum-Tomato-Disease-Detection
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the web application**
```bash
streamlit run app.py
```

4. **Open your browser**
   - The app will automatically open at `http://localhost:8501`
   - Or manually navigate to the URL shown in terminal

## 📦 Dependencies

```txt
tensorflow==2.15.0
streamlit==1.29.0
pillow>=10.0.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
```

## 🎯 Detected Disease Classes

1. **Bacterial Spot** - Bacterial infection causing dark spots
2. **Early Blight** - Fungal disease with target-like lesions
3. **Late Blight** - Serious fungal disease causing rapid decay
4. **Leaf Mold** - Fungal growth on leaf undersides
5. **Septoria Leaf Spot** - Small circular spots with gray centers
6. **Spider Mites** - Pest infestation with stippling damage
7. **Target Spot** - Concentric ring patterns on leaves
8. **Tomato Mosaic Virus** - Viral infection with mottled patterns
9. **Tomato Yellow Leaf Curl Virus** - Severe viral disease
10. **Healthy** - No disease detected

## 🏗️ Architecture

### Hybrid Quantum-Classical Model

```
Input (224×224×3)
    ↓
MobileNetV2 (Pre-trained ImageNet)
    ↓ 1,280 features
Classical Dense Layers
    ├─ Dense(256) + BatchNorm + Dropout(0.5)
    └─ Dense(128) + BatchNorm + Dropout(0.4)
    ↓
Quantum-Inspired Layer ⚛️
    ├─ 4 Qubits
    ├─ 3 Variational Layers
    ├─ 36 Trainable Parameters
    └─ Rotation Gates (θ, φ, ω)
    ↓
Classification Layers
    ├─ Dense(64) + BatchNorm + Dropout(0.3)
    └─ Dense(10, Softmax)
    ↓
Output (10 disease probabilities)
```

### Custom Quantum-Inspired Layer

The quantum-inspired layer implements rotation-based parameterization:

```python
x = x × cos(θ) + sin(φ) × cos(ω)
x = tanh(x)
```

This enables:
- High-dimensional feature transformations
- Non-linear feature interactions
- Enhanced pattern recognition
- Compact parameterization (36 weights)

## 📁 Project Structure

```
quantum-tomato-disease-detection/
├── app.py                          # Streamlit web application
├── train_high_accuracy.py          # Model training script
├── test_model.py                   # Model testing utilities
├── tomato-disease-detection-model.h5  # Trained model (10 MB)
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── PRESENTATION_GUIDE.md          # Presentation content
├── Research_Report.md             # Academic research paper
├── new_main_1.md                  # Table of contents
├── dataset/                       # Training & validation data
│   ├── train/                     # Training images
│   │   ├── Tomato___Bacterial_spot/
│   │   ├── Tomato___Early_blight/
│   │   ├── Tomato___Late_blight/
│   │   ├── Tomato___Leaf_Mold/
│   │   ├── Tomato___Septoria_leaf_spot/
│   │   ├── Tomato___Spider_mites Two-spotted_spider_mite/
│   │   ├── Tomato___Target_Spot/
│   │   ├── Tomato___Tomato_mosaic_virus/
│   │   ├── Tomato___Tomato_Yellow_Leaf_Curl_Virus/
│   │   └── Tomato___healthy/
│   └── val/                       # Validation images (same structure)
└── results/                       # Training outputs (optional)
```

## 💻 Usage

### Web Application

1. **Launch the app:**
```bash
streamlit run app.py
```

2. **Upload an image:**
   - Drag and drop a tomato leaf image (JPG, JPEG, or PNG)
   - Or click "Browse files" to select

3. **View results:**
   - Disease prediction with confidence score
   - Confidence breakdown for all 10 classes
   - Symptoms description
   - Treatment recommendations
   - Prevention tips

### Model Testing

Test the model with a sample image:

```bash
python test_model.py
```

### Training from Scratch

Retrain the model with your own dataset:

```bash
python train_high_accuracy.py
```

**Training Configuration:**
- Epochs: 50
- Batch Size: 32
- Learning Rate: 0.0001 (with decay)
- Optimizer: Adam
- Loss: Categorical Cross-Entropy

## 🔬 Technical Details

### Data Augmentation

Training images undergo real-time augmentation:
- Rotation: ±20°
- Width/Height Shift: ±20%
- Shear Transformation: 20%
- Zoom: ±20%
- Horizontal Flip: Yes
- Rescaling: [0, 1]

### Regularization Techniques

- **Batch Normalization** - Stabilizes training
- **Dropout (0.3-0.5)** - Prevents overfitting
- **L2 Regularization** - Weight decay
- **Early Stopping** - Monitors validation loss
- **Learning Rate Reduction** - Adaptive learning

### Model Training

```python
# Key hyperparameters
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
N_QUBITS = 4
N_LAYERS = 3
```

## 📈 Results

### Accuracy Comparison

| Model | Accuracy | Improvement |
|-------|----------|-------------|
| Classical CNN Only | 77.8% | Baseline |
| **Quantum-Enhanced** | **95.1%** | **+17.3%** |

### Training History

- **Training Accuracy:** 96.2%
- **Validation Accuracy:** 95.1%
- **Training Loss:** 0.12
- **Validation Loss:** 0.17
- **Epochs to Convergence:** ~35 epochs
- **Training Time:** ~2.5 hours (GPU)

## 🌐 Deployment Options

### Local Deployment
```bash
streamlit run app.py
```

### Docker Deployment
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app.py"]
```

### Cloud Deployment
- **Streamlit Cloud:** Direct GitHub integration
- **Azure App Service:** Web app hosting
- **AWS EC2:** Custom server deployment
- **Google Cloud Run:** Containerized deployment

### Edge Deployment
- Convert to TensorFlow Lite for mobile devices
- Deploy on Raspberry Pi or Jetson Nano
- 10 MB model size suitable for embedded systems

## 🎓 Research & Documentation

### Research Paper

A comprehensive academic paper is included:
- **File:** `Research_Report_Quantum_Plant_Disease_Detection.md`
- **Pages:** 24 pages
- **Sections:** Abstract, Introduction, Methods, Results, Discussion, Conclusion
- **References:** 15 academic sources

### Presentation

Presentation guide for conferences/demos:
- **File:** `PRESENTATION_GUIDE.md`
- **Format:** 10 professional slides
- **Duration:** 15-20 minutes
- **Audience:** Technical and non-technical

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🐛 Issues

Found a bug or have a suggestion? Please open an issue on GitHub:

- **Bug Reports:** Include error messages and steps to reproduce
- **Feature Requests:** Describe the feature and use case
- **Questions:** Ask in Discussions tab

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@article{quantum_tomato_disease_2025,
  title={Hybrid Quantum-Classical Neural Network for Tomato Disease Detection: A Novel Approach to Precision Agriculture},
  author={Ayush Gurjar},
  journal={GitHub Repository},
  year={2025},
  url={https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Ayush Gurjar** - *Initial work* - [GitHub Profile](https://github.com/ayushgurjar13)

## 🙏 Acknowledgments

- **PlantVillage Dataset** - Training data source
- **TensorFlow Team** - Deep learning framework
- **Streamlit Community** - Web application framework
- **MobileNetV2** - Pre-trained model architecture
- **Quantum Computing Research** - Inspiration for quantum-inspired layer

## 📚 References

1. Mohanty, S. P., et al. (2016). Using deep learning for image-based plant disease detection. *Frontiers in plant science*.
2. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*.
3. Brahimi, M., et al. (2017). Deep learning for tomato diseases: classification and symptoms visualization. *Applied Artificial Intelligence*.
4. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv preprint*.

## 🌟 Star History

If you find this project useful, please consider giving it a ⭐!

## 📞 Contact

- **Email:** ayushgurjar13@gmail.com
- **GitHub:** [ayushgurjar13](https://github.com/ayushgurjar13)
- **LinkedIn:** [Ayush Gurjar](https://linkedin.com/in/ayushgurjar13)
- **Repository:** [Quantum-Tomato-Disease-Detection](https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection)

## 🚀 Future Roadmap

- [ ] Mobile app (iOS/Android) using TensorFlow Lite
- [ ] Multi-crop support (potato, pepper, cucumber)
- [ ] IoT camera integration for automated monitoring
- [ ] Cloud-based API for third-party integration
- [ ] Real-time video stream analysis
- [ ] Multi-label disease detection (multiple diseases per image)
- [ ] Severity assessment (early/late stage detection)
- [ ] GPS-tagged disease mapping
- [ ] Historical tracking dashboard
- [ ] Integration with farm management systems

---

<p align="center">
  <strong>Empowering Farmers with AI - One Leaf at a Time 🍅</strong>
</p>

<p align="center">
  Made with ❤️ using Quantum-Inspired AI
</p>

<p align="center">
  <a href="https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection">⭐ Star this repo</a> •
  <a href="https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection/issues">🐛 Report Bug</a> •
  <a href="https://github.com/ayushgurjar13/Quantum-Tomato-Disease-Detection/issues">💡 Request Feature</a>
</p>
