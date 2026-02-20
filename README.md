# Student Fail Prediction

ML Classification Project to predict whether a student will pass/fail exams based on their academic performance indicators.

## Features

- **attendance** - Student attendance percentage (0-100%)
- **study_hours** - Hours studied per week (0-30)
- **assignments** - Assignments completed out of 10
- **past_marks** - Previous exam marks (0-100%)
- **sleep_hours** - Average sleep hours per night (4-10)

## ML Models Used

1. **Logistic Regression** - 97% accuracy
2. **Random Forest** - 94% accuracy

## Skills Learned

- Data preprocessing
- Feature engineering
- Logistic Regression
- Random Forest Classification

## Files

- `student_predictor_excel.py` - Main Python script
- `student_data.xlsx` - Training data (500 student records)
- `student_predictions.xlsx` - Predictions output

## Installation

```bash
pip install pandas numpy scikit-learn openpyxl
```

## Usage

```bash
python student_predictor_excel.py
```

The script will:
1. Load student data from `student_data.xlsx`
2. Train both models on the data
3. Make predictions on all students
4. Save results to `student_predictions.xlsx`

## Creating Your Own Data

Create an Excel file with these columns:
- attendance
- study_hours
- assignments
- past_marks
- sleep_hours
- pass (optional - for training data)

Then update the script to load your Excel file instead.
