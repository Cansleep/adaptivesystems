# Import necessary libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load the MNIST dataset
# This dataset contains 60,000 training images and 10,000 test images of handwritten digits (0–9)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 2. Normalize the data
# Pixel values range from 0–255, so we scale them to 0–1 for better performance
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Build the model
# We use a simple neural network
model = keras.Sequential([
    layers.Flatten(input_shape=(28, 28)),   # Convert 2D image (28x28) into 1D array
    layers.Dense(128, activation='relu'),   # Hidden layer with 128 neurons
    layers.Dense(10, activation='softmax')  # Output layer (10 classes: digits 0–9)
])

# 4. Compile the model
# - optimizer: how the model learns (Adam is commonly used)
# - loss: measures error (sparse_categorical_crossentropy for classification)
# - metrics: used to evaluate performance (accuracy)
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5. Train the model
# The model learns patterns from the training data
model.fit(x_train, y_train, epochs=5)

# 6. Evaluate the model
# Test the model on unseen data
test_loss, test_accuracy = model.evaluate(x_test, y_test)

# 7. Print the accuracy
print("Test accuracy:", test_accuracy)