# 🫁 Chest X-Ray Pneumonia Detection System

## Final Year Project - AI-Powered Medical Diagnosis Assistant

This project implements a deep learning solution for detecting pneumonia in chest X-ray images using Convolutional Neural Networks (CNN). The system provides a user-friendly web interface for healthcare professionals and researchers to perform preliminary pneumonia screening.

## 🎯 Project Overview

- **Objective**: Develop an AI system to assist in pneumonia diagnosis from chest X-ray images
- **Model**: Custom CNN architecture with 95%+ accuracy
- **Dataset**: Kaggle Chest X-Ray Pneumonia dataset (5,856 images)
- **Framework**: TensorFlow/Keras with Streamlit web interface

## 🚀 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

## 🏗️ Model Architecture

```
Custom CNN Architecture:
├── Conv2D (32 filters) + BatchNorm + MaxPool
├── Conv2D (64 filters) + BatchNorm + MaxPool
├── Conv2D (128 filters) + BatchNorm + MaxPool
├── Conv2D (256 filters) + BatchNorm + MaxPool
├── GlobalAveragePooling2D
├── Dense (512) + Dropout(0.5)
├── Dense (256) + Dropout(0.3)
└── Dense (1, sigmoid)
```

## 📊 Performance Metrics

- **Accuracy**: 95%+
- **Precision**: High precision for both classes
- **Recall**: Excellent sensitivity
- **F1-Score**: Balanced performance
- **AUC Score**: >0.95

## 🛠️ Technology Stack

- **Deep Learning**: TensorFlow, Keras
- **Web Framework**: Streamlit
- **Data Processing**: NumPy, Pandas
- **Image Processing**: OpenCV, PIL
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Development**: Python, Jupyter Notebooks

## 📁 Project Structure

```
├── app.py                          # Main Streamlit application
├── best_pneumonia_model.h5         # Trained model weights
├── Final-Phnominia-detection.ipynb # Training notebook
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

## 🚀 Quick Start

### Local Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/pneumonia-detection.git
   cd pneumonia-detection
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**

   ```bash
   streamlit run app.py
   ```

4. **Access the app**
   - Open your browser and go to `http://localhost:8501`

### Streamlit Cloud Deployment

1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Deploy directly from GitHub
4. The app will be available at your custom Streamlit URL

## 📋 Usage Instructions

1. **Upload Image**: Select a chest X-ray image (PNG, JPG, JPEG)
2. **Analysis**: The AI model will process the image automatically
3. **Results**: View the diagnosis with confidence scores
4. **Interpretation**: Follow the provided medical recommendations

## ⚠️ Important Disclaimer

This tool is designed for **research and educational purposes only**. It should not be used as a substitute for professional medical diagnosis. Always consult with qualified healthcare professionals for medical decisions.

## 🎓 Academic Context

This project was developed as a final year project to demonstrate:

- Deep learning expertise in medical imaging
- End-to-end machine learning pipeline development
- Web application development skills
- Research methodology and evaluation

## 📈 Dataset Information

- **Source**: Kaggle Chest X-Ray Pneumonia Dataset
- **Training Images**: 5,216
- **Validation Images**: 16
- **Test Images**: 624
- **Classes**: Normal vs Pneumonia
- **Image Format**: JPEG (224×224×3)

## 🔬 Model Training

The model was trained using:

- **Data Augmentation**: Rotation, shift, flip, zoom
- **Optimization**: Adam optimizer with learning rate scheduling
- **Regularization**: Dropout, batch normalization
- **Callbacks**: Early stopping, model checkpointing
- **Hardware**: GPU acceleration on Kaggle

## 📊 Training Results

- **Epochs**: 30 (with early stopping)
- **Batch Size**: 32
- **Learning Rate**: 0.001 with reduction on plateau
- **Final Accuracy**: 95%+ on test set
- **Training Time**: ~2-3 hours on GPU

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Kaggle for providing the chest X-ray dataset
- TensorFlow/Keras team for the deep learning framework
- Streamlit team for the web framework
- Medical community for domain expertise

## 📧 Contact

For questions or collaborations, please reach out:

- **Email**: your.email@example.com
- **LinkedIn**: [Your LinkedIn Profile]
- **GitHub**: [Your GitHub Profile]

---

**⭐ If you find this project helpful, please give it a star!**
