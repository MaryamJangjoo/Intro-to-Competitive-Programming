import pandas as pd
import numpy as np
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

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
    
    print("Preprocessing complete.")
    return X, y, X_submission, test_ids

def build_model(train_features):
    """Builds and compiles a Keras Sequential model."""
    print("\nStep 3: Building the TensorFlow Model...")
    
    # Create a normalization layer and adapt it to the training data
    normalizer = layers.Normalization()
    normalizer.adapt(np.array(train_features))
    
    model = keras.Sequential([
        normalizer,
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3), # Dropout layer to prevent overfitting
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid') # Sigmoid for binary classification output
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name='accuracy')]
    )
    
    model.summary()
    return model

def plot_history(history, path='output'):
    """Plots training & validation accuracy and loss."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title('Accuracy over Epochs')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title('Loss over Epochs')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    
    plt.tight_layout()
    if not os.path.exists(path):
        os.makedirs(path)
    file_path = os.path.join(path, 'training_history.png')
    plt.savefig(file_path)
    print(f"\nTraining history plot saved to {file_path}")
    plt.show()

def create_submission_file(model, X_submission, test_ids, path='output'):
    """Makes predictions and creates the submission file."""
    print("\nStep 5: Creating Submission File...")
    
    predictions_prob = model.predict(X_submission).flatten()
    predictions = (predictions_prob > 0.5).astype(bool)
    
    submission_df = pd.DataFrame({
        'PassengerId': test_ids,
        'Transported': predictions
    })
    
    if not os.path.exists(path):
        os.makedirs(path)
    
    file_path = os.path.join(path, 'submission_tf.csv')
    submission_df.to_csv(file_path, index=False)
    print(f"Submission file created successfully at: {file_path}")

if __name__ == "__main__":
    train_df, test_df = load_data()
    
    if train_df is not None:
        X, y, X_submission, test_ids = preprocess_and_feature_engineer(train_df, test_df)
        
        # Split data for training and validation
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        model = build_model(X_train)
        
        # Define EarlyStopping callback
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        print("\nStep 4: Training the Model...")
        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=100, # Train for more epochs, EarlyStopping will find the best one
            batch_size=32,
            callbacks=[early_stopping],
            verbose=2
        )
        
        plot_history(history)
        
        create_submission_file(model, X_submission, test_ids)
