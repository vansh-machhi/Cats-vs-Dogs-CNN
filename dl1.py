# Import required libraries
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# 1️⃣ Load the dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 2️⃣ Preprocess the images

# Normalize pixel values (0-255 → 0-1)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape images to include channel dimension
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 3️⃣ Build CNN architecture
model = Sequential([

    # First Convolution Layer
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),

    # First Pooling Layer
    MaxPooling2D((2,2)),

    # Second Convolution Layer
    Conv2D(64, (3,3), activation='relu'),

    # Second Pooling Layer
    MaxPooling2D((2,2)),

    # Flatten layer
    Flatten(),

    # Fully connected layer
    Dense(128, activation='relu'),

    # Output layer (10 digits: 0-9)
    Dense(10, activation='softmax')
])

# Show model structure
model.summary()

# 4️⃣ Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 5️⃣ Train the model
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_split=0.1
)

# 6️⃣ Evaluate the model
test_loss, test_accuracy = model.evaluate(x_test, y_test)

print("Test Accuracy:", test_accuracy)
print("Test Loss:", test_loss)

# 7️⃣ Predict a sample image
import numpy as np

sample = x_test[0].reshape(1,28,28,1)
prediction = model.predict(sample)

print("Predicted Digit:", np.argmax(prediction))
print("Actual Digit:", y_test[0])

# 8️⃣ Display the sample image
plt.imshow(x_test[0].reshape(28,28), cmap='gray')
plt.title("Sample Image")
plt.show()