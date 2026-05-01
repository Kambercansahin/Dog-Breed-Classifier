#  Dog Breed Classifier (EfficientNet-B1 & FastAPI)



---

<a name="english"></a>

# 🇺🇸 English

## Overview
This project is an end-to-end deep learning application that classifies **10 different dog breeds** using the **EfficientNet-B1** architecture.

The model was trained using **Transfer Learning** and deployed as a production-ready REST API with **FastAPI**.

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision
- **Model Architecture:** EfficientNet-B1 (Pre-trained on ImageNet)
- **Web API:** FastAPI, Uvicorn
- **Hardware Support:** Apple Silicon (MPS), CUDA, CPU

---

## 📂 Project Structure

```bash
Dog-Breed-Classifier/
│
├── api.py
├── main.py
├── setup_data.py
├── train_test_.py
├── utils.py
├── requirements.txt
│
├── models/
│   └── model.pth
│
└── README.md
```

### File Descriptions

- `api.py` → FastAPI server for image upload and prediction
- `main.py` → Model training and fine-tuning pipeline
- `setup_data.py` → Data loading, preprocessing, augmentation
- `train_test_.py` → Training and evaluation loops
- `models/` → Saved model weight files
- `utils.py` → Utility/helper functions

---

## Installation & Usage

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Dog-Breed-Classifier.git
cd Dog-Breed-Classifier
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the API

```bash
python api.py
```

### 4️⃣ Test the Model

Open your browser and go to:

```bash
http://127.0.0.1:8000/docs
```

Upload a dog image using the Swagger UI and get an instant prediction.

---

<a name="turkish"></a>

# 🇹🇷 Türkçe

## Genel Bakış

Bu proje, **EfficientNet-B1** mimarisini kullanarak **10 farklı köpek cinsini** sınıflandıran uçtan uca bir derin öğrenme uygulamasıdır.

Model, **Transfer Learning** yöntemiyle eğitilmiş ve **FastAPI** kullanılarak REST API olarak servis edilmiştir.

---

## 🛠️ Kullanılan Teknolojiler

- **Derin Öğrenme:** PyTorch, Torchvision
- **Model Mimarisi:** EfficientNet-B1 (ImageNet pretrained)
- **Web API:** FastAPI, Uvicorn
- **Donanım Desteği:** Apple Silicon (MPS), CUDA, CPU

---

## 📂 Proje Yapısı

```bash
Dog-Breed-Classifier/
│
├── api.py
├── main.py
├── setup_data.py
├── train_test_.py
├── utils.py
├── requirements.txt
│
├── models/
│   └── model.pth
│
└── README.md
```

### Dosya Açıklamaları

- `api.py` → Görsel yükleme ve tahmin işlemleri için FastAPI sunucusu
- `main.py` → Model eğitim süreci
- `setup_data.py` → Veri yükleme, augmentation ve preprocessing işlemleri
- `train_test_.py` → Eğitim ve test döngüleri
- `models/` → Eğitilmiş model ağırlıkları
- `utils.py` → Yardımcı fonksiyonlar

---

## Kurulum ve Kullanım

### 1️⃣ Repoyu Klonlayın

```bash
git clone https://github.com/KULLANICI_ADIN/Dog-Breed-Classifier.git
cd Dog-Breed-Classifier
```

### 2️⃣ Gerekli Paketleri Kurun

```bash
pip install -r requirements.txt
```

### 3️⃣ API Sunucusunu Başlatın

```bash
python api.py
```

### 4️⃣ Modeli Test Edin

Tarayıcıdan şu adrese gidin:

```bash
http://127.0.0.1:8000/docs
```

Swagger UI üzerinden bir köpek fotoğrafı yükleyerek anlık tahmin sonucu alabilirsiniz.

---

## Features

- Transfer Learning with EfficientNet-B1
- Real-time image prediction API
- FastAPI Swagger documentation
- GPU acceleration support
- Modular project structure

---

## Future Improvements

- Add more dog breeds
- Docker support
- Deploy on cloud platforms
- Frontend web interface
- Model performance monitoring