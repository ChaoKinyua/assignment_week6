import numpy as np
import tensorflow as tf
import keras
from keras import layers, models
from keras.applications.mobilenet_v2 import MobileNetV2
from keras.optimizers import Adam as kerasAdam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

def load_data():
    """Load preprocessed data"""
    print("Loading data...")
    images = np.load('data/processed/images.npy')
    labels = np.load('data/processed/labels.npy')
    label_map = np.load('data/processed/label_map.npy', allow_pickle=True).item()
    
    print(f"✓ Images: {images.shape}")
    print(f"✓ Labels: {labels.shape}")
    
    return images, labels, label_map

def split_data(images, labels):
    """Split train/val/test"""
    # Train/Temp split (80/20)
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Temp to Val/Test (50/50)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"\nData Split:")
    print(f"  Train: {X_train.shape}")
    print(f"  Val: {X_val.shape}")
    print(f"  Test: {X_test.shape}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_model(num_classes):
    """Build MobileNetV2 model (lightweight)"""
    print("\nBuilding MobileNetV2 model...")
    
    # Load pre-trained MobileNetV2 (already trained on ImageNet)
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers (transfer learning)
    base_model.trainable = False
    
    # Add custom layers
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    model.compile(
        optimizer=kerasAdam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"✓ Model created")
    print(f"  Total parameters: {model.count_params():,}")
    
    return model

def train_model(model, X_train, y_train, X_val, y_val):
    """Train the model"""
    print("\nTraining model...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=20,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            )
        ]
    )
    
    print("✓ Training complete")
    return history

def evaluate_model(model, X_test, y_test, label_map):
    """Evaluate model performance"""
    print("\nEvaluating model...")
    
    # Predictions
    y_pred = np.argmax(model.predict(X_test), axis=1)
    
    # Accuracy
    accuracy = np.mean(y_pred == y_test)
    print(f"✓ Test Accuracy: {accuracy*100:.2f}%")
    
    # Classification report
    print("\nClassification Report:")
    class_names = [label_map[i] for i in range(len(label_map))]
    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('reports/03_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 03_confusion_matrix.png")
    
    return accuracy

def plot_training_history(history):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val', linewidth=2)
    axes[0].set_title('Model Accuracy', fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val', linewidth=2)
    axes[1].set_title('Model Loss', fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('reports/02_training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 02_training_history.png")

def save_model(model):
    """Save model"""
    os.makedirs('models', exist_ok=True)
    model.save('models/recyclables_classifier.h5')
    print(f"✓ Model saved: models/recyclables_classifier.h5")
    
    # Get model size
    model_size = os.path.getsize('models/recyclables_classifier.h5') / (1024*1024)
    print(f"  Model size: {model_size:.2f} MB")

def main():
    print("="*50)
    print("EDGE AI - MODEL TRAINING")
    print("="*50 + "\n")
    
    # Load data
    images, labels, label_map = load_data()
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(images, labels)
    
    # Build model
    num_classes = len(label_map)
    model = build_model(num_classes)
    
    # Train model
    history = train_model(model, X_train, y_train, X_val, y_val)
    
    # Plot training
    plot_training_history(history)
    
    # Evaluate
    accuracy = evaluate_model(model, X_test, y_test, label_map)
    
    # Save
    save_model(model)
    
    print("\n" + "="*50)
    print("✓ TRAINING COMPLETE")
    print("="*50)

if __name__ == "__main__":
    main()