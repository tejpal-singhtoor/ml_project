# ml_project
//Training the model to recognize the fashion iteams 
# 1. IMPORT LIBRARIES
# We need TensorFlow and Keras for the model, NumPy for array operations,
# and Matplotlib for visualizing our data and results.

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

print(f"TensorFlow Version: {tf.__version__}")

# 2. LOAD THE DATASET
# The Fashion MNIST dataset is conveniently included in Keras.
# We load it into training and testing sets.
(train_images, train_labels), (test_images, test_labels) = keras.datasets.fashion_mnist.load_data()

# train_images/labels = The data our model will learn from.
# test_images/labels  = The data our model will be tested on (unseen data).

# 3. PRE-PROCESS THE DATA
# The images are 28x28 NumPy arrays, with pixel values from 0 to 255.
# We "normalize" them by dividing by 255.0 to make all values between 0 and 1.
# This makes training the network more stable.
train_images = train_images / 255.0
test_images = test_images / 255.0

# Store the class names for later (the labels are just numbers 0-9)
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# 4. EXPLORE THE DATA (using Matplotlib)
# Let's see what our data looks like. We'll plot the first 25 images
# from the training set with their class names.
print("\n--- Displaying First 25 Training Images ---")
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    # Show the image (cmap=plt.cm.binary makes it black and white)
    plt.imshow(train_images[i], cmap=plt.cm.binary)
    # Show the label (using our class_names list)
    plt.xlabel(class_names[train_labels[i]])
plt.suptitle("Sample Images from the Training Data", fontsize=16)
plt.show()


# 5. BUILD THE MODEL
# We'll build a simple "Sequential" model, which is a stack of layers.

model = keras.Sequential([
    # This layer "flattens" the 2D 28x28 image into a 1D array of 784 pixels.
    # It's the input layer.
    keras.layers.Flatten(input_shape=(28, 28)),

    # This is a "Dense" (fully connected) layer with 128 neurons.
    # 'relu' (Rectified Linear Unit) is a standard, effective activation function.
    # This is our "hidden layer."
    keras.layers.Dense(128, activation='relu'),

    # This is the "output layer." It has 10 neurons, one for each class.
    # 'softmax' activation converts the output into a probability distribution,
    # so all 10 neuron outputs add up to 1.
    keras.layers.Dense(10, activation='softmax')
])

# 6. COMPILE THE MODEL
# Before training, we need to configure the model's settings.
model.compile(
    # 'adam' is a popular and effective optimizer. It adjusts the model's
    # internal parameters to minimize the loss.
    optimizer='adam',

    # This is our loss function. 'sparse_categorical_crossentropy' is used
    # when your labels are simple integers (like 0, 1, 2...).
    loss='sparse_categorical_crossentropy',

    # We ask the model to report its 'accuracy' (percentage of
    # images correctly classified) during training.
    metrics=['accuracy']
)

# You can print a summary of the model
print("\n--- Model Summary ---")
model.summary()


# 7. TRAIN THE MODEL
print("\n--- Starting Model Training ---")
# We call model.fit() to start the training process.
# We train for 10 "epochs" (10 full passes over the entire training dataset).
# We also provide the test data as "validation_data" so we can see
# how the model performs on unseen data during training.
history = model.fit(
    train_images,
    train_labels,
    epochs=10,
    validation_data=(test_images, test_labels)
)
print("--- Model Training Finished ---")


# 8. EVALUATE ACCURACY ON TEST DATA
# Now, we check the model's final performance on the test set.
print("\n--- Evaluating Model on Test Data ---")
test_loss, test_acc = model.evaluate(test_images,  test_labels, verbose=2)
print(f'\nTest accuracy: {test_acc * 100:.2f}%')


# 9. PLOT TRAINING HISTORY (using Matplotlib)
# 'history.history' contains the accuracy and loss for both
# training and validation for each epoch.
print("\n--- Plotting Training History ---")

plt.figure(figsize=(14, 6))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim([0.5, 1])
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.ylim([0, 1])
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')

plt.suptitle("Model Performance Over Time", fontsize=16)
plt.show()


# 10. MAKE AND VISUALIZE PREDICTIONS (using Matplotlib & NumPy)
print("\n--- Visualizing Model Predictions ---")
# Get the model's predictions for the entire test set
predictions = model.predict(test_images)

# We'll create a couple of helper functions to make our plots nice.

def plot_image(i, predictions_array, true_label, img):
    """Plots the i-th image, its predicted label, and the true label."""
    true_label, img = true_label[i], img[i]
    plt.grid(False)
    plt.xticks([])
    plt.yticks([])
    plt.imshow(img, cmap=plt.cm.binary)

    predicted_label = np.argmax(predictions_array)

    # Color the label red if the prediction is wrong, blue if correct
    if predicted_label == true_label:
        color = 'blue'
    else:
        color = 'red'

    plt.xlabel(f"Predicted: {class_names[predicted_label]}\n(True: {class_names[true_label]})", color=color)

def plot_value_array(i, predictions_array, true_label):
    """Plots the bar chart of the model's 10 output probabilities."""
    true_label = true_label[i]
    plt.grid(False)
    plt.xticks(range(10))
    plt.yticks([])
    # Create a bar plot of the 10 probabilities
    thisplot = plt.bar(range(10), predictions_array, color="#777777")
    plt.ylim([0, 1])
    predicted_label = np.argmax(predictions_array)

    # Color the bars: red for predicted, blue for true
    thisplot[predicted_label].set_color('red')
    thisplot[true_label].set_color('blue')

# Now, let's plot the first 15 test images, their predicted labels,
# and the true labels.
num_rows = 5
num_cols = 3
num_images = num_rows * num_cols
plt.figure(figsize=(2 * 2 * num_cols, 2 * num_rows))
for i in range(num_images):
    # Plot the image and its label
    plt.subplot(num_rows, 2 * num_cols, 2 * i + 1)
    plot_image(i, predictions[i], test_labels, test_images)
    # Plot the probability bar chart
    plt.subplot(num_rows, 2 * num_cols, 2 * i + 2)
    plot_value_array(i, predictions[i], test_labels)
plt.tight_layout()
plt.suptitle("Model Predictions on Test Images (Blue=Correct, Red=Wrong)", fontsize=16, y=1.02)
plt.show()

print("\n--- Project Complete ---")
