# Import libraries
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Load dataset (MNIST as example)
# Images of handwritten digits (0–9)
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Normalize data (scale values from 0–255 to 0–1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Build the Multilayer Perceptron model
model = models.Sequential()

# Input layer (flatten 28x28 image into vector)
model.add(layers.Flatten(input_shape=(28, 28)))

# Hidden Layer 1 (learn basic features)
model.add(layers.Dense(128, activation='relu'))

# Hidden Layer 2 (learn more complex features)
model.add(layers.Dense(64, activation='relu'))

# Output Layer (10 classes: digits 0–9)
model.add(layers.Dense(10, activation='softmax'))

# 4. Compile the model
model.compile(
    optimizer='adam',                        # learning method
    loss='sparse_categorical_crossentropy',  # error function
    metrics=['accuracy']                     # performance measure
)

# 5. Train the model
model.fit(x_train, y_train, epochs=5)

# 6. Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)

print("Test Accuracy:", accuracy)