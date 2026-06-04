# Heart Disease Prediction Using Machine Learning and Neural Networks

## Overview

This project predicts the presence of heart disease using the Cleveland Heart Disease dataset. I used Python to clean and prepare the data, explore the features, train traditional machine learning models, and compare them with an Artificial Neural Network.

The goal of this project is to understand how clinical features such as age, chest pain type, blood pressure, cholesterol, maximum heart rate, exercise-induced angina, ST depression, and thalassemia results can help predict whether a patient has heart disease.

## Objectives

- Load and inspect the Cleveland Heart Disease dataset
- Handle missing values marked with `?`
- Convert the original diagnosis column into a binary target
- Encode categorical variables
- Standardize numerical features
- Explore class distribution, feature patterns, and correlations
- Train traditional machine learning models
- Tune selected models using GridSearchCV
- Build and evaluate an Artificial Neural Network
- Compare all models using classification metrics
- Select the best model based on the final results

## Dataset Overview

The dataset contains 303 patient records with clinical and demographic features.

The main features include:

- `age`: Age of the patient
- `sex`: Sex of the patient
- `cp`: Chest pain type
- `trestbps`: Resting blood pressure
- `chol`: Serum cholesterol
- `fbs`: Fasting blood sugar
- `restecg`: Resting electrocardiographic results
- `thalach`: Maximum heart rate achieved
- `exang`: Exercise-induced angina
- `oldpeak`: ST depression induced by exercise
- `slope`: Slope of the peak exercise ST segment
- `ca`: Number of major vessels colored by fluoroscopy
- `thal`: Thalassemia test result
- `num`: Original heart disease diagnosis value

The original `num` column contained values from 0 to 4. It was converted into a binary target:

- `0`: No heart disease
- `1`: Heart disease present

## Workflow Summary

- Imported the required Python libraries
- Loaded the dataset and assigned column names
- Replaced `?` values with missing values
- Filled missing values in `ca` and `thal` using mode imputation
- Converted the target variable into a binary classification target
- Applied one-hot encoding to categorical variables
- Standardized numerical features using `StandardScaler`
- Split the data into training and testing sets
- Explored feature distributions and class balance
- Created visualizations to understand feature relationships
- Trained Logistic Regression, Decision Tree, Random Forest, and SVM models
- Tuned Random Forest and SVM using GridSearchCV
- Built an ANN using TensorFlow and Keras
- Compared all models using the same evaluation metrics

## Models Used

### Traditional Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine

### Artificial Neural Network

The ANN was built using a Sequential model. It used two hidden layers with ReLU activation and dropout layers to reduce overfitting. The output layer used sigmoid activation because this is a binary classification problem.

ANN structure:

- Input layer based on the processed feature count
- Hidden layer with 32 neurons
- Dropout layer with a 0.30 dropout rate
- Hidden layer with 16 neurons
- Dropout layer with a 0.30 dropout rate
- Output layer with 1 neuron
- Sigmoid activation for the final prediction

## Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

Recall was treated as an important metric because this is a medical prediction problem. A false negative can be risky because it means a patient with heart disease may be predicted as healthy.

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8689 | 0.8333 | 0.8929 | 0.8621 | 0.9621 |
| Decision Tree | 0.7541 | 0.7241 | 0.7500 | 0.7368 | 0.7538 |
| Random Forest | 0.9016 | 0.8438 | 0.9643 | 0.9000 | 0.9567 |
| SVM | 0.9016 | 0.8438 | 0.9643 | 0.9000 | 0.9708 |
| ANN | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9610 |

## Model Comparison

### Performance Comparison Chart

The chart below compares all trained models using accuracy, precision, recall, F1 score, and ROC-AUC. It helps identify which model performed best across different evaluation metrics.

![Model Performance Comparison](Images/model_comparison.png)

### ROC Curve Comparison

The ROC curve below compares the ability of each model to separate patients with heart disease from patients without heart disease. A higher ROC-AUC score means the model has better class separation.

![ROC Curve Comparison](Images/roc_curve_comparison.png)

## Visualizations

The notebook includes the following visualizations:

- Class distribution chart
- Feature distribution plots
- Correlation heatmap
- Confusion matrices for each model
- Feature importance chart for Random Forest
- ROC curve comparison
- Model performance comparison chart
- ANN training loss curve
- ANN training accuracy curve
- ANN confusion matrix
- ANN ROC curve

## Insights

1. The dataset is fairly balanced, so no special class balancing technique was needed.
2. SVM achieved the highest ROC-AUC score.
3. SVM and Random Forest achieved the highest accuracy.
4. SVM and Random Forest also achieved strong recall, which is useful for a medical prediction task.
5. Logistic Regression performed well and gave results close to the ANN.
6. Decision Tree had the weakest performance among the tested models.
7. The ANN performed well, but it did not outperform the best traditional model.
8. The results show that a more complex model is not always the best choice for a small structured dataset.

## Final Model

SVM was selected as the best model because it achieved the highest ROC-AUC score while also keeping strong accuracy, recall, and F1 score.

Random Forest was also a strong model, but SVM showed better class separation based on ROC-AUC.

## Limitations

- The dataset contains only 303 records.
- The target variable was converted from multiple disease levels into a binary class.
- The model was tested using one dataset only.
- Missing values were handled using mode imputation.
- External clinical validation was not performed.

This project is for machine learning practice and should not be used as a real medical diagnosis tool.

## Output

- Cleaned and processed dataset
- Traditional machine learning model results
- Tuned Random Forest and SVM models
- ANN model results
- Confusion matrices
- ROC curve comparison
- Model performance comparison
- Final model selection

## Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras

## Author

**Akila Kavinda Herath**

Built as part of my university Artificial Intelligence and Machine Learning assignment.
