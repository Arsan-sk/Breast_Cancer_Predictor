# 🔬 Breast Cancer Prediction

A machine learning application that predicts whether a tumor is **malignant** or **benign** using a trained Support Vector Machine (SVM) model. This project demonstrates a complete ML pipeline with an interactive web-based interface built with Streamlit.

## 📋 About This Project

This project is an end-to-end machine learning solution designed to assist in breast cancer diagnosis prediction. Using the Wisconsin Breast Cancer Dataset, an SVM model has been trained to classify tumors based on 30 different diagnostic measurements. The model is deployed as an interactive web application that allows users to input tumor characteristics and receive instant predictions with confidence metrics.

## ✨ Features

- **Interactive Web Interface**: User-friendly Streamlit application for making predictions
- **Real-time Predictions**: Input tumor measurements using sliders and get instant results
- **Model Metrics Dashboard**: View accuracy, confusion matrix, and classification reports
- **Data Visualization**: Heatmap visualization of model performance
- **Pre-trained SVM Model**: Already trained and serialized for immediate use
- **Professional UI**: Clean, well-organized layout with emoji icons and intuitive design

## 🎯 What It Does

1. **Data Loading**: Loads the UCI Breast Cancer Dataset containing 569 samples and 30 features
2. **Model Prediction**: Uses a trained SVM classifier to predict tumor classification
3. **Interactive Input**: Provides sliders for all 30 tumor measurements, normalized to dataset ranges
4. **Result Display**: Shows whether the tumor is classified as "Malignant" (dangerous) or "Benign" (non-cancerous)
5. **Performance Analytics**: Displays model accuracy, confusion matrix, and detailed classification metrics

## 📊 Model Information

- **Algorithm**: Support Vector Machine (SVM)
- **Dataset**: Wisconsin Breast Cancer Dataset (UCI Machine Learning Repository)
- **Features**: 30 diagnostic measurements (mean radius, texture, perimeter, area, smoothness, etc.)
- **Accuracy**: Tested on 20% hold-out test set with detailed performance metrics
- **Target Classes**: Benign (0) and Malignant (1)

## 🚀 Installation & Setup

### Prerequisites
- Python 3.7 or higher
- pip (Python package manager)

### Clone the Repository

```bash
# Clone this repository to your local machine
git clone https://github.com/Arsan-sk/breast-cancer-prediction.git

# Navigate into the project directory
cd breast-cancer-prediction
```

### Install Dependencies

```bash
# Create a virtual environment (optional but recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### Required Packages

The project uses the following Python libraries:
- `streamlit` - Web application framework
- `scikit-learn` - Machine learning library
- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `matplotlib` - Data visualization
- `seaborn` - Statistical data visualization

## 📖 How to Use

1. **Start the Application**:
   ```bash
   streamlit run main.py
   ```
   The app will open in your default browser (typically `http://localhost:8501`)

2. **View Model Metrics**:
   - Check the sidebar for model accuracy percentage
   - View the confusion matrix visualization
   - Expand the classification report for detailed metrics

3. **Make a Prediction**:
   - Scroll down to "Enter Tumor Measurements" section
   - Use the sliders to adjust the 30 tumor characteristics
   - Sliders are pre-populated with dataset mean values
   - Click the "🔍 Predict" button to get the prediction
   - The result will display whether the tumor is Benign or Malignant

## 📁 Project Structure

```
breast-cancer-prediction/
├── main.py                              # Main Streamlit application
├── Breast_canser_predict_model.pickle   # Trained SVM model (serialized)
└── README.md                            # This file
```

## 🔧 Technical Details

### Model Training (Behind the Scenes)
The SVM model was trained using the Wisconsin Breast Cancer Dataset with the following characteristics:
- Training/Test Split: 80/20
- Preprocessing: Feature scaling using StandardScaler
- Kernel: Optimized for binary classification
- Cross-validation: Used to tune hyperparameters and prevent overfitting

### Data Features
The model considers 30 measurements for each tumor:
- Radius, Texture, Perimeter, Area, Smoothness
- Compactness, Concavity, Concave Points, Symmetry, Fractal Dimension
- And their corresponding mean, standard error, and worst values

## 📝 What We Accomplished

This project includes:
✅ Complete ML pipeline from data loading to prediction  
✅ Trained and serialized SVM classification model  
✅ Interactive web application with Streamlit  
✅ Real-time prediction capability  
✅ Comprehensive model performance metrics and visualizations  
✅ Professional user interface with clear data presentation  
✅ Documentation and setup instructions for reproducibility  

## 👨‍💻 Author

**Sheikh Mohammed Arsan**
- GitHub: [@Arsan-sk](https://github.com/Arsan-sk)
- Focus: Machine Learning, Neural Networks, and Data Science
- This project demonstrates practical ML application development and model deployment

## 📄 License

This project is provided as-is for educational and learning purposes.

## 📚 References

- [UCI Machine Learning Repository - Breast Cancer Dataset](https://archive.ics.uci.edu/ml/datasets/breast+cancer+wisconsin+(diagnostic))
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 🤝 Contributing

Feel free to fork this project and submit pull requests for any improvements or bug fixes.

---

**Note**: This model is for educational and demonstration purposes. Medical predictions should always be validated by qualified healthcare professionals.
