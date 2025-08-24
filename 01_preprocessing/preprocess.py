import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

def load_data(train_path='./data/train.csv', test_path='./data/test.csv'):
    """Loads train and test data from CSV files."""
    print("Loading data...")
    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print("Data loaded successfully.")
        return train_df, test_df
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure the data files are in the correct directory.")
        return None, None

def feature_engineer(df):
    """Creates new features and extracts information from existing ones."""
    print("Performing feature engineering...")
    
    # 1. Extract GroupID and PassengerNum from PassengerId
    df[['GroupID', 'PassengerNum']] = df['PassengerId'].str.split('_', expand=True)
    
    # 2. Extract Deck, Cabin_num, and Side from Cabin
    df['Cabin'].fillna('Unknown/0/Unknown', inplace=True)
    df[['Deck', 'Cabin_num', 'Side']] = df['Cabin'].str.split('/', expand=True)
    
    # 3. Create TotalExpenditure and NoSpending features
    expenditure_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df['TotalExpenditure'] = df[expenditure_cols].sum(axis=1)
    df['NoSpending'] = (df['TotalExpenditure'] == 0).astype(int)
    
    print("New features created: GroupID, Deck, Side, TotalExpenditure, NoSpending")
    return df

def preprocess_data(train_df, test_df):
    """Applies a full preprocessing pipeline to the data."""
    print("Starting preprocessing pipeline...")
    
    # Store test PassengerIds for submission file
    test_ids = test_df['PassengerId']
    # Store train labels
    train_labels = train_df['Transported']
    
    # Drop labels from train_df for concatenation
    train_df = train_df.drop('Transported', axis=1)
    
    # 1. Combine train and test data for consistent processing
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    
    # 2. Apply Feature Engineering
    combined_df = feature_engineer(combined_df)

    # 3. Handle Missing Values
    print("Handling missing values...")
    # Numerical columns: fill with median (robust to outliers)
    numerical_cols = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalExpenditure']
    for col in numerical_cols:
        median_val = combined_df[col].median()
        combined_df[col].fillna(median_val, inplace=True)
        
    # Categorical columns: fill with mode
    categorical_cols = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side']
    for col in categorical_cols:
        mode_val = combined_df[col].mode()[0]
        combined_df[col].fillna(mode_val, inplace=True)
    
    # Convert Cabin_num to numeric, filling errors with median
    combined_df['Cabin_num'] = pd.to_numeric(combined_df['Cabin_num'], errors='coerce')
    combined_df['Cabin_num'].fillna(combined_df['Cabin_num'].median(), inplace=True)

    # 4. Encode Categorical Features
    print("Encoding categorical features...")
    # Convert boolean features to int
    bool_cols = ['CryoSleep', 'VIP']
    for col in bool_cols:
        combined_df[col] = combined_df[col].astype(int)
        
    # One-Hot Encode nominal categorical features
    # This is safer than Label Encoding as it doesn't create a false order
    nominal_cols = ['HomePlanet', 'Destination', 'Deck', 'Side']
    combined_df = pd.get_dummies(combined_df, columns=nominal_cols, drop_first=True, dtype=int)

    # 5. Scale Numerical Features
    print("Scaling numerical features...")
    # Select all columns that are now numerical
    cols_to_scale = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalExpenditure', 'Cabin_num']
    scaler = StandardScaler()
    combined_df[cols_to_scale] = scaler.fit_transform(combined_df[cols_to_scale])
    
    # 6. Drop original and unnecessary columns
    print("Dropping unnecessary columns...")
    cols_to_drop = ['PassengerId', 'Name', 'Cabin', 'GroupID', 'PassengerNum']
    combined_df.drop(columns=cols_to_drop, inplace=True)
    
    # 7. Split back into train and test sets
    train_processed = combined_df.iloc[:len(train_df)]
    test_processed = combined_df.iloc[len(train_df):]
    
    # Re-attach the label to the training data
    train_processed['Transported'] = train_labels.astype(int)
    
    print("Preprocessing complete.")
    return train_processed, test_processed

def save_data(df, path, filename):
    """Saves a dataframe to a CSV file in the specified path."""
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Directory '{path}' created.")
    
    full_path = os.path.join(path, filename)
    df.to_csv(full_path, index=False)
    print(f"Data saved successfully to {full_path}")


if __name__ == "__main__":
    # Main execution block
    
    # 1. Load data
    train_df, test_df = load_data()
    
    if train_df is not None and test_df is not None:
        # 2. Preprocess data
        train_final, test_final = preprocess_data(train_df, test_df)
        
        # 3. Save processed data
        output_dir = 'processed_data'
        save_data(train_final, output_dir, 'train_processed.csv')
        save_data(test_final, output_dir, 'test_processed.csv')
        
        print("\n--- Final Processed Training Data Sample ---")
        print(train_final.head())
