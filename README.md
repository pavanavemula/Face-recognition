# Face Recognition with OpenCV & Deep Learning

This project demonstrates a **real-time face recognition system** using **OpenCV integration with AI and deep learning algorithms**.  
It processes images and video streams, detects faces, extracts features, and recognizes individuals with high accuracy.

## 🚀 Features
- Real-time video streaming and face detection.  
- Face alignment and normalization for consistent accuracy.  
- Feature extraction using **LBPH, HOG, and CNN-based deep learning models**.  
- Face encoding into a **128-dimensional feature vector**.  
- Classification using **k-Nearest Neighbors (k-NN)**.  
- Accuracy tracking and visualization using Matplotlib.  

## 🛠️ Methodology
1. **Data Collection**:  
   - Images collected and labeled for training/testing.  
   - Dataset includes varied lighting, viewpoints, and expressions.  

2. **Face Detection**:  
   - Haar Cascades (ML-based object detection).  
   - Histogram of Oriented Gradients (HOG).  
   - Deep Learning CNN models for robust detection.  

3. **Face Alignment & Normalization**:  
   - Facial landmark detection (e.g., using Dlib).  
   - Affine Transformation for alignment.  
   - Histogram Equalization for lighting normalization.  

4. **Feature Extraction**:  
   - Local Binary Patterns Histograms (LBPH).  
   - Histogram of Oriented Gradients (HOG).  
   - Deep Learning (CNN) for high-dimensional feature vectors.  

5. **Encoding & Classification**:  
   - Convert facial features into numerical vectors.  
   - Use **k-NN classifier** to identify faces.  

6. **Evaluation**:  
   - Accuracy, Precision, Recall, and F1-Score measured.  
   - Accuracy trends visualized over time.  

## 📊 Results
- **Real-time recognition** from live video feed.  
- Accuracy tracked and visualized dynamically.  
- System successfully recognizes familiar faces with high accuracy using **k-NN**.  

## 🖥️ Tech Stack
- Python  
- OpenCV  
- Dlib  
- scikit-learn  
- Matplotlib  
- Deep Learning (CNNs)  

## 🔧 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/face-recognition-ml.git
