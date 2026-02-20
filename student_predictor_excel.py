"""
Student Performance Predictor - Excel Data Version
==================================================
ML Classification Project that reads data from Excel, trains the model,
and makes predictions on new student data.

This version:
1. Reads student data from an Excel file
2. Trains the model on the data
3. Makes predictions on new student data
4. Saves results back to Excel
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# Try to import openpyxl for Excel support
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("Warning: pandas not installed. Using numpy only.")

# ============================================================================
# 1. DATA LOADING - Load data from Excel
# ============================================================================

def load_data_from_excel(filepath, sheet_name=0):
    """
    Load student data from Excel file.
    
    Expected columns in Excel:
    - attendance (0-100)
    - study_hours (hours per week)
    - assignments (0-10)
    - past_marks (0-100)
    - sleep_hours (hours per night)
    - pass (0 or 1) - optional for training data
    """
    if not HAS_PANDAS:
        print("Error: pandas is required to read Excel files.")
        print("Please install: pip install pandas openpyxl")
        return None, None, None
    
    try:
        # Read Excel file
        df = pd.read_excel(filepath, sheet_name=sheet_name)
        print(f"Loaded {len(df)} records from {filepath}")
        print(f"Columns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return None

def create_sample_excel(filepath='student_data.xlsx'):
    """
    Create a sample Excel file with student data for demonstration.
    """
    if not HAS_PANDAS:
        print("Error: pandas is required to create Excel files.")
        return False
    
    # Create sample data
    np.random.seed(42)
    n_samples = 500
    
    data = {
        'attendance': np.random.uniform(50, 100, n_samples),
        'study_hours': np.random.uniform(0, 30, n_samples),
        'assignments': np.random.randint(0, 11, n_samples),
        'past_marks': np.random.uniform(30, 95, n_samples),
        'sleep_hours': np.random.uniform(4, 10, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target variable
    pass_score = (
        df['attendance'] * 0.25 +
        df['study_hours'] * 2 +
        df['assignments'] * 3 +
        df['past_marks'] * 0.4 +
        (10 - np.abs(df['sleep_hours'] - 7)) * 5
    )
    
    pass_threshold = pass_score.mean()
    df['pass'] = (pass_score >= pass_threshold).astype(int)
    
    # Save to Excel
    df.to_excel(filepath, index=False, sheet_name='Student Data')
    print(f"Created sample Excel file: {filepath}")
    print(f"  - {n_samples} student records")
    print(f"  - Pass rate: {df['pass'].mean()*100:.1f}%")
    
    return df

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

def engineer_features(X):
    """
    Create additional features from existing data.
    """
    attendance = X[:, 0]
    study_hours = X[:, 1]
    assignments = X[:, 2]
    past_marks = X[:, 3]
    sleep_hours = X[:, 4]
    
    # Study efficiency
    study_efficiency = study_hours / (attendance + 1)
    
    # Assignment completion rate
    assignment_rate = assignments / 10
    
    # Sleep quality
    sleep_quality = 1 - np.abs(sleep_hours - 7) / 3
    sleep_quality = np.clip(sleep_quality, 0, 1)
    
    # Academic engagement
    academic_engagement = (
        attendance * 0.3 +
        study_hours * 3 +
        assignments * 5 +
        past_marks * 0.3
    )
    
    # Risk score
    risk_score = (
        (100 - attendance) * 0.3 +
        (10 - study_hours) * 2 +
        (10 - assignments) * 3 +
        (100 - past_marks) * 0.2
    )
    
    X_engineered = np.column_stack([
        X,
        study_efficiency,
        assignment_rate,
        sleep_quality,
        academic_engagement,
        risk_score
    ])
    
    return X_engineered

# ============================================================================
# 3. PREPROCESSING
# ============================================================================

def preprocess_data(X, y, test_size=0.2, random_state=42):
    """
    Preprocess data for machine learning.
    """
    X_engineered = engineer_features(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_engineered, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

# ============================================================================
# 4. MODEL TRAINING
# ============================================================================

def train_models(X_train, y_train):
    """
    Train both Logistic Regression and Random Forest models.
    """
    # Logistic Regression
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)
    
    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    
    return lr_model, rf_model

# ============================================================================
# 5. EVALUATION
# ============================================================================

def evaluate_models(models, X_test, y_test):
    """
    Evaluate trained models.
    """
    results = {}
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        
        results[name] = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'predictions': y_pred
        }
        
        print(f"\n{'='*50}")
        print(f"Model: {name}")
        print(f"{'='*50}")
        print(f"Accuracy:  {results[name]['Accuracy']:.4f}")
        print(f"Precision: {results[name]['Precision']:.4f}")
        print(f"Recall:    {results[name]['Recall']:.4f}")
        print(f"F1-Score:  {results[name]['F1-Score']:.4f}")
    
    return results

# ============================================================================
# 6. PREDICTION FUNCTION
# ============================================================================

def predict_students(student_data, lr_model, rf_model, scaler):
    """
    Predict pass/fail for new students.
    student_data: dict or list of dicts
    """
    if isinstance(student_data, dict):
        student_data = [student_data]
    
    predictions = []
    
    for student in student_data:
        # Extract features
        X = np.array([[
            student['attendance'],
            student['study_hours'],
            student['assignments'],
            student['past_marks'],
            student['sleep_hours']
        ]])
        
        # Engineer features
        X_engineered = engineer_features(X)
        
        # Scale
        X_scaled = scaler.transform(X_engineered)
        
        # Predictions
        lr_pred = lr_model.predict(X_scaled)[0]
        rf_pred = rf_model.predict(X_scaled)[0]
        
        # Probabilities
        lr_proba = lr_model.predict_proba(X_scaled)[0]
        rf_proba = rf_model.predict_proba(X_scaled)[0]
        
        predictions.append({
            'student': student,
            'lr_prediction': 'PASS' if lr_pred == 1 else 'FAIL',
            'lr_pass_prob': f"{lr_proba[1]*100:.1f}%",
            'rf_prediction': 'PASS' if rf_pred == 1 else 'FAIL',
            'rf_pass_prob': f"{rf_proba[1]*100:.1f}%"
        })
    
    return predictions

# ============================================================================
# 7. SAVE RESULTS TO EXCEL
# ============================================================================

def save_predictions_to_excel(predictions, filepath='predictions.xlsx'):
    """
    Save prediction results to Excel file.
    """
    if not HAS_PANDAS:
        print("Error: pandas is required to save Excel files.")
        return False
    
    # Prepare data
    data = []
    for pred in predictions:
        student = pred['student']
        data.append({
            'Attendance': student['attendance'],
            'Study Hours': student['study_hours'],
            'Assignments': student['assignments'],
            'Past Marks': student['past_marks'],
            'Sleep Hours': student['sleep_hours'],
            'LR Prediction': pred['lr_prediction'],
            'LR Pass Prob': pred['lr_pass_prob'],
            'RF Prediction': pred['rf_prediction'],
            'RF Pass Prob': pred['rf_pass_prob']
        })
    
    df = pd.DataFrame(data)
    df.to_excel(filepath, index=False, sheet_name='Predictions')
    print(f"\nSaved predictions to: {filepath}")
    
    return True

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*60)
    print("STUDENT PERFORMANCE PREDICTOR - EXCEL VERSION")
    print("="*60)
    
    if not HAS_PANDAS:
        print("\nError: This script requires pandas and openpyxl.")
        print("Please install with: pip install pandas openpyxl")
        return None, None, None
    
    # Option 1: Create sample Excel file (for demonstration)
    print("\n[1] Creating sample Excel data...")
    sample_file = 'student_data.xlsx'
    df = create_sample_excel(sample_file)
    
    # Option 2: Load from existing Excel file (uncomment to use)
    # print("\n[1] Loading data from Excel...")
    # df = load_data_from_excel('your_excel_file.xlsx')
    
    if df is None:
        return None, None, None
    
    # Display sample data
    print("\n[2] Sample of loaded data:")
    print(df.head(10).to_string())
    
    # Extract features and target
    print("\n[3] Preparing features and target...")
    feature_columns = ['attendance', 'study_hours', 'assignments', 'past_marks', 'sleep_hours']
    X = df[feature_columns].values
    y = df['pass'].values
    
    print(f"    Total samples: {len(X)}")
    print(f"    Features: {len(feature_columns)}")
    print(f"    Pass rate: {y.mean()*100:.1f}%")
    
    # Preprocessing
    print("\n[4] Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)
    print(f"    Training: {len(X_train)} samples")
    print(f"    Testing: {len(X_test)} samples")
    
    # Train models
    print("\n[5] Training models...")
    lr_model, rf_model = train_models(X_train, y_train)
    print("    Logistic Regression - Trained")
    print("    Random Forest - Trained")
    
    # Evaluate
    print("\n[6] Evaluating models...")
    models = {'Logistic Regression': lr_model, 'Random Forest': rf_model}
    results = evaluate_models(models, X_test, y_test)
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['F1-Score'])
    print(f"\n[7] Best Model: {best_model_name} (F1-Score: {results[best_model_name]['F1-Score']:.4f})")
    
    # Predict on all students and save results
    print("\n[8] Making predictions on all students...")
    
    # Create student data list for prediction
    student_data = []
    for i in range(len(df)):
        student_data.append({
            'attendance': df.iloc[i]['attendance'],
            'study_hours': df.iloc[i]['study_hours'],
            'assignments': df.iloc[i]['assignments'],
            'past_marks': df.iloc[i]['past_marks'],
            'sleep_hours': df.iloc[i]['sleep_hours']
        })
    
    predictions = predict_students(student_data, lr_model, rf_model, scaler)
    
    # Save predictions to Excel
    output_file = 'student_predictions.xlsx'
    save_predictions_to_excel(predictions, output_file)
    
    # Display sample predictions
    print("\n[9] Sample Predictions:")
    print(f"    {'Att':>6} {'Study':>6} {'Assign':>7} {'Past':>6} {'Sleep':>6} | {'LR Pred':>8} {'LR %':>7} | {'RF Pred':>8} {'RF %':>7}")
    print("    " + "-" * 75)
    
    for i in range(min(10, len(predictions))):
        p = predictions[i]
        s = p['student']
        print(f"    {s['attendance']:6.1f} {s['study_hours']:6.1f} {s['assignments']:7.0f} {s['past_marks']:6.1f} {s['sleep_hours']:6.1f} | {p['lr_prediction']:>8} {p['lr_pass_prob']:>7} | {p['rf_prediction']:>8} {p['rf_pass_prob']:>7}")
    
    print("\n" + "="*60)
    print("TRAINING AND PREDICTION COMPLETED!")
    print("="*60)
    
    return lr_model, rf_model, scaler

if __name__ == "__main__":
    main()
