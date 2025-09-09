# 🚀 Kaggle GPU Training Guide for Disaster Prediction AI

## 📋 Overview
This guide helps you train your disaster prediction AI models on Kaggle's free tier GPUs for faster training and better performance.

## 🎯 Why Use Kaggle for Training?

### ✅ **Free GPU Access**
- **Tesla P100** or **T4 GPUs** with 16GB memory
- **30 hours per week** of free GPU time
- **Mixed precision training** for 2x faster training

### ✅ **Optimized Environment**
- Pre-installed ML libraries (PyTorch, scikit-learn)
- **Collaborative notebooks** with version control
- **Dataset hosting** and sharing capabilities

## 🚀 Quick Start on Kaggle

### Step 1: Upload Dataset to Kaggle
1. Go to [kaggle.com/datasets](https://kaggle.com/datasets)
2. Click **"New Dataset"**
3. Upload your `Natural_Disasters_in_India .csv` file
4. Make it **public** or keep **private** for your use
5. Note the dataset path: `/kaggle/input/your-dataset-name/`

### Step 2: Create New Kaggle Notebook
1. Go to [kaggle.com/code](https://kaggle.com/code)
2. Click **"New Notebook"**
3. Enable **GPU accelerator** in settings (⚙️ → Accelerator → GPU)
4. Set **Internet** to "On" for downloading libraries

### Step 3: Upload Project Notebooks
Copy the contents of these notebooks to Kaggle:

#### 🔥 **Primary Training Notebook (GPU)**
- **`4_AI_Model_Development_Training_PyTorch.ipynb`** ← Use this for Kaggle GPU training

#### 📊 **Supporting Notebooks (CPU)**
- `1_Data_Cleaning_Preprocessing.ipynb`
- `2_Data_Analysis_Visualization.ipynb` 
- `3_Feature_Engineering_ML.ipynb`
- `5_Model_Evaluation_Prediction_Pipeline.ipynb`

## 💡 Kaggle Training Strategy

### 🔥 **GPU Training (Primary)**
Run **`4_AI_Model_Development_Training_PyTorch.ipynb`** on Kaggle with GPU:
- **PyTorch LSTM models** - Time series forecasting
- **CNN-LSTM hybrids** - Advanced pattern recognition
- **Mixed precision training** - 2x faster on GPU
- **Memory optimization** - Efficient for 16GB limit

### 💻 **CPU Training (Secondary)**
Traditional ML models train efficiently on CPU:
- **Random Forest** - Parallel training with all CPU cores
- **XGBoost** - GPU-accelerated XGBoost available on Kaggle
- **Logistic Regression** - Fast linear models

## 🛠️ Kaggle-Specific Code Features

### 🔍 **Auto-Environment Detection**
```python
# Automatic detection of Kaggle vs local environment
KAGGLE_ENV = '/kaggle/working' in os.getcwd()
if KAGGLE_ENV:
    data_path = '/kaggle/input/disasters/Natural_Disasters_in_India .csv'
else:
    data_path = '../Datasets/Natural_Disasters_in_India .csv'
```

### 🔥 **GPU Optimization**
```python
# Automatic GPU detection and optimization
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# Mixed precision for 2x speed boost
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)
```

### 💾 **Memory Management**
```python
# Efficient batch sizes for Kaggle GPU
batch_size = 16 if torch.cuda.is_available() else 32

# Memory cleanup
torch.cuda.empty_cache()
```

## 📊 Expected Performance on Kaggle

### ⏱️ **Training Times**
- **PyTorch LSTM**: ~5-10 minutes on GPU
- **Traditional ML**: ~2-5 minutes on CPU
- **Total training time**: ~15-20 minutes

### 🎯 **Performance Metrics**
- **Time Series (LSTM)**: R² = 0.4-0.8
- **Classification**: Accuracy = 65-85%
- **Risk Assessment**: MAE = 15-50

## 🔄 Complete Kaggle Workflow

### **Option A: Single Notebook Training**
1. Upload data to Kaggle dataset
2. Create new notebook with GPU enabled
3. Copy `4_AI_Model_Development_Training_PyTorch.ipynb` 
4. Run all cells to train models
5. Download trained models

### **Option B: Full Pipeline**
1. Run notebooks 1-3 locally for data preparation
2. Upload processed data to Kaggle
3. Run notebook 4 (PyTorch training) on Kaggle GPU
4. Download models and run notebook 5 locally

## 📁 File Management on Kaggle

### **Input Files** (Read-only)
- Your uploaded dataset: `/kaggle/input/your-dataset/`
- Other user datasets: `/kaggle/input/username/dataset-name/`

### **Working Directory** (Read-write)
- Current notebook: `/kaggle/working/`
- Save models here: `/kaggle/working/models/`

### **Output Directory** (Persistent)
- Final results: Save to `/kaggle/working/` and commit notebook
- Download models after training completion

## 🔧 Troubleshooting

### **Common Issues**

#### 🚨 "CUDA out of memory"
```python
# Reduce batch size
batch_size = 8  # Instead of 32

# Clear GPU cache
torch.cuda.empty_cache()

# Use gradient checkpointing
torch.utils.checkpoint.checkpoint()
```

#### 🚨 "Dataset not found"
```python
# Check available datasets
import os
print(os.listdir('/kaggle/input/'))

# Update path in notebook
data_path = '/kaggle/input/your-actual-dataset-name/Natural_Disasters_in_India .csv'
```

#### 🚨 "Time limit exceeded"
```python
# Reduce epochs for quick training
epochs = 25  # Instead of 100

# Use smaller models
hidden_size = 32  # Instead of 64
```

## 📈 Performance Monitoring

### **Track GPU Usage**
```python
# Monitor GPU memory
print(f"GPU memory: {torch.cuda.memory_allocated()/1e6:.1f}MB")

# Training speed
import time
start_time = time.time()
# ... training code ...
print(f"Training time: {time.time() - start_time:.1f} seconds")
```

### **Model Checkpointing**
```python
# Save best model during training
if val_loss < best_loss:
    torch.save(model.state_dict(), '/kaggle/working/best_model.pth')
    best_loss = val_loss
```

## 🎉 Success Checklist

- ✅ Dataset uploaded to Kaggle
- ✅ GPU accelerator enabled in notebook settings  
- ✅ PyTorch models training successfully on GPU
- ✅ Mixed precision training working (2x speed boost)
- ✅ Models saved to working directory
- ✅ Training completed within time limits
- ✅ Models downloaded for local deployment

## 🔗 Useful Kaggle Links

- **Create Dataset**: https://kaggle.com/datasets/new
- **New Notebook**: https://kaggle.com/code/new
- **GPU Documentation**: https://kaggle.com/docs/efficient-gpu-usage
- **PyTorch Examples**: https://kaggle.com/learn/intro-to-deep-learning

---

**🎯 Goal**: Train high-performance disaster prediction models using Kaggle's free GPU resources for faster, more accurate AI training!