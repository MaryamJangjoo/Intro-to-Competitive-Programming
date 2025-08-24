import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

def load_data(train_path='data/train.csv', test_path='data/test.csv'):
    """Loads train and test data from the local data directory."""
    print("Step 1: Loading data...")
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print("Data loaded successfully.")
        return train_df, test_df
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure the 'data' folder with CSV files exists inside the current directory.")
        return None, None

def preprocess_and_feature_engineer(train_df, test_df):
    """Applies a full preprocessing and feature engineering pipeline."""
    print("\nStep 2: Preprocessing and Feature Engineering...")
    
    test_ids = test_df['PassengerId']
    train_labels = train_df['Transported']
    train_df = train_df.drop('Transported', axis=1)
    
    combined_df = pd.concat([train_df, test_df], ignore_index=True)

    # --- Feature Engineering ---
    combined_df['Cabin'].fillna('Unknown/0/Unknown', inplace=True)
    combined_df[['Deck', 'Cabin_num', 'Side']] = combined_df['Cabin'].str.split('/', expand=True)
    
    expenditure_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    combined_df['TotalExpenditure'] = combined_df[expenditure_cols].sum(axis=1)
    
    # --- Handle Missing Values ---
    numerical_cols = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalExpenditure']
    for col in numerical_cols:
        combined_df[col].fillna(combined_df[col].median(), inplace=True)
        
    categorical_cols = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side']
    for col in categorical_cols:
        combined_df[col].fillna(combined_df[col].mode()[0], inplace=True)
    
    combined_df['Cabin_num'] = pd.to_numeric(combined_df['Cabin_num'], errors='coerce').fillna(0)

    # --- Encode & Scale ---
    combined_df['CryoSleep'] = combined_df['CryoSleep'].astype(int)
    combined_df['VIP'] = combined_df['VIP'].astype(int)
    
    nominal_cols = ['HomePlanet', 'Destination', 'Deck', 'Side']
    combined_df = pd.get_dummies(combined_df, columns=nominal_cols, drop_first=True, dtype=int)

    cols_to_scale = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalExpenditure', 'Cabin_num']
    scaler = StandardScaler()
    combined_df[cols_to_scale] = scaler.fit_transform(combined_df[cols_to_scale])
    
    cols_to_drop = ['PassengerId', 'Name', 'Cabin']
    combined_df.drop(columns=cols_to_drop, inplace=True)
    
    X = combined_df.iloc[:len(train_df)]
    X_submission = combined_df.iloc[len(train_df):]
    y = train_labels.astype(int)
    
    print("Preprocessing complete.")
    return X, y, X_submission, test_ids

def train_and_evaluate(X, y):
    """Splits data, trains an MLPClassifier, and evaluates it."""
    print("\nStep 3: Training and Evaluating the Model...")
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples.")
    
    model = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        max_iter=500,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=15
    )
    
    model.fit(X_train, y_train)
    
    y_pred_val = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred_val)
    
    print("\n--- Model Evaluation ---")
    print(f"Validation Accuracy: {accuracy:.4f}")
    print("Classification Report on Validation Set:")
    print(classification_report(y_val, y_pred_val))
    
    return model

def create_submission_file(model, X_submission, test_ids, path='output'):
    """Makes predictions and creates the submission file."""
    print("\nStep 4: Creating Submission File...")
    
    predictions = model.predict(X_submission)
    
    submission_df = pd.DataFrame({
        'PassengerId': test_ids,
        'Transported': predictions.astype(bool)
    })
    
    if not os.path.exists(path):
        os.makedirs(path)
    
    file_path = os.path.join(path, 'submission.csv')
    submission_df.to_csv(file_path, index=False)
    print(f"Submission file created successfully at: {file_path}")

if __name__ == "__main__":
    train_df, test_df = load_data()
    
    if train_df is not None:
        X, y, X_submission, test_ids = preprocess_and_feature_engineer(train_df, test_df)
        trained_model = train_and_evaluate(X, y)
        create_submission_file(trained_model, X_submission, test_ids)
