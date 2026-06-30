import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical

# Load dataset
(xtrain, ytrain), (xtest, ytest) = fashion_mnist.load_data()

# Normalize
xtrain = xtrain / 255.0
xtest = xtest / 255.0

# Reshape for CNN
xtrain = xtrain.reshape(-1, 28, 28, 1)
xtest = xtest.reshape(-1, 28, 28, 1)

# One-hot encoding
ytrain = to_categorical(ytrain, 10)
ytest = to_categorical(ytest, 10)

# CNN Model
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(xtrain, ytrain, epochs=5, validation_data=(xtest, ytest))

# Save model
model.save("model.h5")

print("✅ Model trained and saved!")