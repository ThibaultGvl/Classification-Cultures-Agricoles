
import tensorflow as tf
import matplotlib.pyplot as plt

def modelfit(model, X_train, Y_train, X_val, Y_val, class_weights, epochs):
    history = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=epochs,
        batch_size=32,
        class_weight=class_weights,  # Intégration des pondérations de classes
        verbose=1
    )
    return history


def plot_history(history, title="Training history"):
    """
    Plots a model's training history (returned by fit())
    """
    plt.figure(figsize=(10, 3))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.legend()
    
    plt.suptitle(title)
    plt.show()