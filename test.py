from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

# Load the MNIST test data
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

# Load the trained model
model = keras.models.load_model("handwriting_model.h5")

# Normalize the test data
x_test = x_test / 255.0

index = 0  # change to any index 0-9999
plt.imshow(x_test[index], cmap='gray')
plt.title(f"Actual: {y_test[index]}")
plt.show()

prediction = np.argmax(model.predict(x_test[index].reshape(1,28,28)))
print(f"Predicted: {prediction}")
