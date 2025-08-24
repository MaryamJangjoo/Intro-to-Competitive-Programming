# In the name of God

import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras import layers, losses, Sequential

def download_and_prepare_datasets(batch_size=32, validation_split=0.2, seed=42):
    """Downloads the Stack Overflow dataset and creates train, validation, and test sets."""
    print("Step 1: Downloading and preparing datasets...")
    url = "https://storage.googleapis.com/download.tensorflow.org/data/stack_overflow_16k.tar.gz"
    
    # FIX: The get_file function with untar=True already returns the correct path to the extracted directory.
    # The extra path manipulation was causing the error.
    dataset_dir = tf.keras.utils.get_file(
        "stack_overflow_16k.tar.gz",
        url,
        untar=True,
        cache_dir='.',
        cache_subdir=''
    )

    # Create training and validation datasets from the 'train' directory
    train_ds = tf.keras.utils.text_dataset_from_directory(
        os.path.join(dataset_dir, 'train'),
        batch_size=batch_size,
        validation_split=validation_split,
        subset='training',
        seed=seed
    )
    val_ds = tf.keras.utils.text_dataset_from_directory(
        os.path.join(dataset_dir, 'train'),
        batch_size=batch_size,
        validation_split=validation_split,
        subset='validation',
        seed=seed
    )
    # Create the test dataset from the 'test' directory
    test_ds = tf.keras.utils.text_dataset_from_directory(
        os.path.join(dataset_dir, 'test'),
        batch_size=batch_size
    )
    print("Datasets created successfully.")
    return train_ds, val_ds, test_ds

def create_text_vectorization_layer(train_ds, max_features=10000, sequence_length=250):
    """Creates and adapts a TextVectorization layer."""
    print("\nStep 2: Creating and adapting the TextVectorization layer...")
    # Extract just the text from the training dataset
    train_text = train_ds.map(lambda text, label: text)
    
    vectorize_layer = layers.TextVectorization(
        max_tokens=max_features,
        output_mode='int',
        output_sequence_length=sequence_length
    )
    # Adapt the layer to the vocabulary of the training text
    vectorize_layer.adapt(train_text)
    print("Vectorization layer is ready.")
    return vectorize_layer

def build_advanced_model(vectorize_layer, num_classes):
    """Builds and compiles an advanced sequential model with an LSTM layer."""
    print("\nStep 3: Building the advanced model...")
    model = Sequential([
        vectorize_layer,
        layers.Embedding(input_dim=len(vectorize_layer.get_vocabulary()), output_dim=64, mask_zero=True),
        layers.Bidirectional(layers.LSTM(64)), # LSTM layer understands word order
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), # Dropout for regularization
        layers.Dense(num_classes) # Output layer with units equal to number of classes
    ])
    
    model.compile(
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer='adam',
        metrics=['accuracy']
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
    file_path = os.path.join(path, 'nlp_training_history.png')
    plt.savefig(file_path)
    print(f"\nTraining history plot saved to {file_path}")
    plt.show()

if __name__ == "__main__":
    # 1. Load Data
    train_ds, val_ds, test_ds = download_and_prepare_datasets()
    
    # 2. Create Vectorization Layer
    vectorize_layer = create_text_vectorization_layer(train_ds)
    
    # 3. Build Model
    num_classes = len(train_ds.class_names)
    model = build_advanced_model(vectorize_layer, num_classes)
    
    # 4. Train Model
    print("\nStep 4: Training the model...")
    # Use EarlyStopping to prevent overfitting and find the best epoch
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10, # Can set a higher number, early stopping will handle it
        callbacks=[early_stopping]
    )
    
    # 5. Evaluate Model
    print("\nStep 5: Evaluating the final model on the test set...")
    loss, accuracy = model.evaluate(test_ds)
    print(f"\n🔥 Test Loss: {loss:.4f}")
    print(f"🎯 Test Accuracy: {accuracy:.4f}")
    
    # 6. Visualize Results
    plot_history(history)
