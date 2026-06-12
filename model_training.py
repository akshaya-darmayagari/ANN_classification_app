# model_training.py
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def get_prepared_data():
    """Loads, splits, and standardizes the Wisconsin Breast Cancer dataset."""
    print("Loading Breast Cancer dataset...")
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Stratified train/validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standardize features (highly critical for 30 high-variance inputs)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Save scaler for runtime preprocessing
    with open('cancer_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Feature scaler saved as 'cancer_scaler.pkl'.")

    # One-hot encode targets for 2-class softmax classification
    y_train_cat = to_categorical(y_train, 2)
    y_val_cat = to_categorical(y_val, 2)

    return X_train_scaled, y_train_cat, X_val_scaled, y_val_cat

def compile_ann():
    """Compiles a regularized feedforward neural network."""
    model = models.Sequential([
        layers.Input(shape=(30,)),
        
        # Dense Layer 1
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Dense Layer 2
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        # Output Layer (2 classes: Malignant, Benign)
        layers.Dense(2, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    X_train, y_train, X_val, y_val = get_prepared_data()
    model = compile_ann()
    model.summary()

    print("\nTraining ANN model...")
    # Train model
    model.fit(
        X_train, y_train,
        epochs=60,
        batch_size=16,
        validation_data=(X_val, y_val),
        verbose=1
    )

    model_name = "cancer_model.h5"
    model.save(model_name)
    print(f"\nModel training finished. Saved model artifact as '{model_name}'.")

if __name__ == '__main__':
    main()