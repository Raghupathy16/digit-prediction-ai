import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# -----------------------------
# 1. Load & preprocess dataset
# -----------------------------
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

# -----------------------------
# 2. Build the model
# -----------------------------
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),   # 28x28 -> 784
    keras.layers.Dense(128, activation='relu'),   # hidden layer
    keras.layers.Dense(10, activation='softmax')  # output layer
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# -----------------------------
# 3. Train the model
# -----------------------------
print("Training the model...")
model.fit(x_train, y_train, epochs=5)

# -----------------------------
# 4. Evaluate on test data
# -----------------------------
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nTest accuracy: {test_acc*100:.2f}%")

# Predict on first test image
predictions = model.predict(x_test[:1])
print("Predicted digit (MNIST sample):", predictions.argmax())

plt.imshow(x_test[0], cmap="gray")
plt.title("MNIST Test Image")
plt.show()

# -----------------------------
# 5. Test with your own image
# -----------------------------
try:
    img = Image.open(r"C:\Users\Raghu\OneDrive\Desktop\js\js\src\my_digit.png").convert("L")
  # Load as grayscale
    img = img.resize((28, 28))                     # Resize
    img_array = np.array(img) / 255.0              # Normalize
    img_array = 1 - img_array                      # Invert (if black digit on white)
    img_array = img_array.reshape(1, 28, 28)       # Reshape

    prediction = model.predict(img_array)
    print("\nPredicted digit (custom image):", prediction.argmax())

    plt.imshow(img, cmap="gray")
    plt.title("Custom Uploaded Image")
    plt.show()

except FileNotFoundError:
    print("\n⚠️ No custom image found. Save a file as 'my_digit.png' in this folder to test.")
