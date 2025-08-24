import pandas as pd
import numpy as np
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV

def load_data(train_path='data/train.csv', test_path='data/test.csv'):
    """Loads train and test data from the local data directory."""
    print("Step 1: Loading data...")
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print("Data loaded successfully.")
        return train_df, test_df
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure the 'data' folder exists.")
        return None, None

def preprocess_for_pipeline(train_df, test_df):
    """
    Performs feature engineering and preprocessing steps that don't involve scaling.
    Scaling will be handled by the pipeline.
    """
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

    # --- Encode Categorical Features ---
    combined_df['CryoSleep'] = combined_df['CryoSleep'].astype(int)
    combined_df['VIP'] = combined_df['VIP'].astype(int)
    
    nominal_cols = ['HomePlanet', 'Destination', 'Deck', 'Side']
    combined_df = pd.get_dummies(combined_df, columns=nominal_cols, drop_first=True, dtype=int)
    
    cols_to_drop = ['PassengerId', 'Name', 'Cabin']
    combined_df.drop(columns=cols_to_drop, inplace=True)
    
    X = combined_df.iloc[:len(train_df)]
    X_submission = combined_df.iloc[len(train_df):]
    y = train_labels.astype(int)
    
    print("Preprocessing complete. Data is ready for the optimization pipeline.")
    return X, y, X_submission, test_ids

def optimize_model(X, y):
    """
    Uses GridSearchCV to find the best hyperparameters for an MLPClassifier
    within a pipeline that includes scaling.
    """
    print("\nStep 3: Optimizing Model with GridSearchCV...")

    # 1. Create a pipeline that first scales the data, then applies the classifier
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(max_iter=500, random_state=42, early_stopping=True, n_iter_no_change=15))
    ])

    # 2. Define a focused parameter grid to search
    # Note: A large grid can take a very long time to run. This is a balanced start.
    param_grid = {
        'mlp__hidden_layer_sizes': [(50, 50), (100,), (100, 50)],
        'mlp__activation': ['relu', 'tanh'],
        'mlp__alpha': [0.0001, 0.001]
    }

    # 3. Set up GridSearchCV
    # cv=3 means 3-fold cross-validation. n_jobs=-1 uses all available CPU cores.
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=3,
        scoring='accuracy',
        verbose=2,
        n_jobs=-1
    )

    # 4. Run the search
    grid_search.fit(X, y)

    # 5. Print the results
    print("\n--- GridSearchCV Results ---")
    print(f"Best Accuracy Score: {grid_search.best_score_:.4f}")
    print("Best Parameters Found:")
    print(grid_search.best_params_)

    return grid_search.best_estimator_

def create_submission_file(best_model, X_submission, test_ids, path='output'):
    """Makes predictions with the best model and creates the submission file."""
    print("\nStep 4: Creating Submission File with the Best Model...")
    
    predictions = best_model.predict(X_submission)
    
    submission_df = pd.DataFrame({
        'PassengerId': test_ids,
        'Transported': predictions.astype(bool)
    })
    
    if not os.path.exists(path):
        os.makedirs(path)
    
    file_path = os.path.join(path, 'submission_optimized.csv')
    submission_df.to_csv(file_path, index=False)
    print(f"Submission file created successfully at: {file_path}")


if __name__ == "__main__":
    train_df, test_df = load_data()
    
    if train_df is not None:
        X, y, X_submission, test_ids = preprocess_for_pipeline(train_df, test_df)
        best_model = optimize_model(X, y)
        create_submission_file(best_model, X_submission, test_ids)
