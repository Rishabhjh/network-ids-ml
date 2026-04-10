# Network Intrusion Detection System

## 🎯 Project Overview
Machine Learning-based Network Intrusion Detection System for malware analysis and network traffic classification.

**Team:** CSAIML060  
**Members:** Utkarsh Jindal, Rishabh Yadav, Utkarsh Singh, Shresth Gupta  
**Supervisor:** Mr. Anand Kumar  
**Branch:** B.Tech.(AIML)/CSE (AIML)

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Project
```bash
python network_ids.py
```

That's it! The program will:
- Generate sample network traffic data
- Train the selected ML model
- Evaluate performance with metrics
- Show real-time detection results
- Save all outputs to folders

## 📊 Features
- ✅ Multi-class attack classification (5 types)
- ✅ Random Forest, SVM, and Deep Neural Network models
- ✅ Automatic data generation
- ✅ Comprehensive evaluation metrics
- ✅ Confusion matrix visualization
- ✅ Real-time detection simulation
- ✅ Model persistence (save/load)

## 📁 Project Structure
```
network-ids-project/
├── network_ids.py              # Main implementation
├── requirements.txt            # Dependencies
├── README.md                   # This file
├── data/                       # Dataset storage
│   └── sample_network_traffic.csv
├── models/                     # Trained models
│   └── random_forest_model.pkl
├── output/                     # Results and visualizations
│   ├── confusion_matrix.png
│   ├── metrics.txt
│   ├── classification_report.txt
│   └── realtime_detection_results.csv
└── docs/                       # Documentation

```

## 🎓 Attack Types Detected
1. **Normal** - Benign traffic
2. **DoS** - Denial of Service attacks
3. **Probe** - Port scanning and probing
4. **R2L** - Remote to Local attacks
5. **U2R** - User to Root privilege escalation

## 📈 Expected Results
- **Accuracy:** 95-97%
- **Precision:** 93-95%
- **Recall:** 94-96%
- **F1-Score:** 94-96%

## 🛠️ Technologies Used
- Python 3.8+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- TensorFlow (optional)

## 📝 For Presentation
All outputs are automatically saved in the `output/` folder:
- Confusion matrix (PNG image)
- Metrics report (TXT file)
- Classification report (TXT file)
- Real-time detection results (CSV file)

## 🎯 UN SDG Alignment
**Goal 9:** Industry, Innovation, and Infrastructure
- Ensuring resilient infrastructure
- Fostering innovation in cybersecurity

## 📧 Support
Contact team members or supervisor for questions.

---
**Good luck with your project! 🚀**
