# 🧠 Alzheimer Disease Detection using CNN and Embedded Learning

This repository contains the implementation of a **Deep Learning–based system for early detection of Alzheimer’s Disease** using **brain MRI images**.  
The project leverages **Convolutional Neural Networks (CNNs)** with **transfer learning** to classify different stages of Alzheimer’s disease and provides predictions through a **web-based interface**.

---

## 📌 Project Overview

Alzheimer’s Disease (AD) is a progressive neurodegenerative disorder that affects memory and cognitive abilities. Early detection is crucial to slow disease progression and improve patient outcomes.

This project automates the diagnosis process by analyzing **MRI brain scans** using deep learning models, reducing dependency on manual interpretation by radiologists.

---

## 🎯 Objectives

- Detect Alzheimer’s Disease from MRI images
- Classify disease stages accurately
- Reduce human error in diagnosis
- Provide a fast, non-invasive, and scalable diagnostic tool
- Deploy the model as a web application for real-time use

---

## 🧪 Dataset

- Brain MRI images dataset (public medical datasets such as OASIS / Kaggle Alzheimer MRI)
- Classes include:
  - No Impairment
  - Very Mild Impairment
  - Mild Impairment
  - Moderate Impairment

---

## 🛠️ Technologies Used

- **Programming Language:** Python  
- **Deep Learning:** CNN, Transfer Learning  
- **Models:** ResNet50, EfficientNet, MobileNet / MobileNetV3  
- **Frameworks:** TensorFlow, Keras  
- **Backend:** Flask / FastAPI  
- **Frontend:** HTML, CSS, JavaScript  
- **Visualization:** Matplotlib, Seaborn  
- **IDE:** VS Code / Jupyter Notebook  

---

## ⚙️ System Architecture

1. User uploads MRI image via web interface  
2. Image preprocessing (resize, normalization, augmentation)  
3. Feature extraction using CNN models  
4. Classification into Alzheimer stages  
5. Prediction result displayed to user  

---

## 🚀 Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/alzheimer-disease-detection.git
cd alzheimer-disease-detection


pip install -r requirements.txt
python app.py
