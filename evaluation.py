# evaluation.py
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

def main():
    model_path = 'cancer_model.h5'
    scaler_path = 'cancer_scaler.pkl'

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"Error: Missing '{model_path}' or '{scaler_path}'. Run model_training.py first.")
        return

    print("Loading test dataset and validation artifacts...")
    data = load_breast_cancer()
    X = data.data
    y = data.target

    # Recreate the exact test partition
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Apply saved scaler transformation
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    X_test_scaled = scaler.transform(X_test)

    # Load model
    model = tf.keras.models.load_model(model_path)

    # 1. Base Evaluation
    print("\nEvaluating model on the test dataset...")
    test_loss, test_acc = model.evaluate(X_test_scaled, to_categorical(y_test, 2), verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")

    # 2. Detailed Classification Report
    predictions = model.predict(X_test_scaled)
    predicted_classes = np.argmax(predictions, axis=1)

    print("\nDetailed Classification Metrics:")
    print(classification_report(y_test, predicted_classes, target_names=data.target_names))

    # 3. Save Confusion Matrix Plot
    print("Generating confusion matrix plot...")
    cm = confusion_matrix(y_test, predicted_classes)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
    disp.plot(cmap=plt.cm.Reds, ax=ax)

    plot_filename = "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(plot_filename)
    print(f"Confusion matrix image saved as '{plot_filename}'.")

if __name__ == '__main__':
    main()