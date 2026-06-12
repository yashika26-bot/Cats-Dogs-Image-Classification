🐱🐶 Cats vs Dogs Image Classifier using SVM

📌 Project Overview

This project implements a Machine Learning-based image classification system that identifies whether an uploaded image belongs to a Cat or a Dog. The model is built using Support Vector Machine (SVM) with Principal Component Analysis (PCA) for dimensionality reduction and is deployed through an interactive Streamlit web application.

⸻

🚀 Features

* Image classification using SVM
* PCA-based feature reduction
* Interactive Streamlit UI
* Upload and classify Cat/Dog images
* Confidence score visualization
* Model persistence using Joblib

⸻

🛠️ Technologies Used

* Python
* Scikit-learn
* OpenCV
* NumPy
* Streamlit
* Joblib
* Matplotlib
* Seaborn

⸻

📂 Project Structure

Cats-vs-Dogs-Classifier/
│
├── app.py
├── streamlit_app.py
├── svm_cats_dogs_model.joblib
├── requirements.txt
├── README.md
│
├── data/
│   └── train/
│       ├── cat.0.jpg
│       ├── dog.0.jpg
│       └── ...
│
└── results/
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── pca_variance.png

⸻

⚙️ Workflow

1. Load Cat and Dog images.
2. Extract image features using:
    * Grayscale pixel values
    * HSV color histograms
3. Apply PCA for dimensionality reduction.
4. Train an SVM classifier.
5. Evaluate performance using:
    * Accuracy
    * Confusion Matrix
    * ROC Curve
6. Save the trained model using Joblib.
7. Deploy using Streamlit.

⸻

▶️ Model Training

Run the following command:

python app.py --data_dir data/train --samples 100

After training, the model will be saved as:

svm_cats_dogs_model.joblib

⸻

🌐 Run Streamlit Application

streamlit run streamlit_app.py

Upload a Cat or Dog image and get predictions with confidence scores.

⸻

📊 Evaluation Metrics

The model generates:

* Classification Report
* Accuracy Score
* ROC-AUC Score
* Confusion Matrix
* PCA Variance Plot

⸻

🎯 Future Improvements

* Use larger datasets for better accuracy.
* Implement CNN-based deep learning models.
* Deploy on Streamlit Cloud.
* Add support for more animal classes.

⸻

👩‍💻 Author

Yashika Sharma

