import numpy as np
import cv2
import os

# -----------------------------
# CONFIG
# -----------------------------
IMG_SIZE = 32
LR = 0.1
EPOCHS = 1000

# -----------------------------
# IMAGE LOADING
# -----------------------------
def load_images(folder, label):
    X, y = [], []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)

        img = cv2.imread(path)
        if img is None:
            continue

        # BIG IMAGE → 32x32
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # normalize
        img = img / 255.0

        # flatten (32x32x3 → 3072)
        img = img.flatten()

        X.append(img)
        y.append(label)

    return np.array(X), np.array(y)

# -----------------------------
# LOAD DATA
# -----------------------------
X_cat, y_cat = load_images("dataset/train/cat", 1)
X_other, y_other = load_images("dataset/train/other", 0)

X_train = np.vstack((X_cat, X_other))
y_train = np.hstack((y_cat, y_other))

X_test_cat, y_test_cat = load_images("dataset/test/cat", 1)
X_test_other, y_test_other = load_images("dataset/test/other", 0)

X_test = np.vstack((X_test_cat, X_test_other))
y_test = np.hstack((y_test_cat, y_test_other))

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# -----------------------------
# MODEL
# -----------------------------
w = np.zeros(X_train.shape[1])  # 3072
b = 0

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# -----------------------------
# TRAINING
# -----------------------------
for epoch in range(EPOCHS):
    z = np.dot(X_train, w) + b
    y_pred = sigmoid(z)

    dw = np.dot(X_train.T, (y_pred - y_train)) / len(y_train)
    db = np.mean(y_pred - y_train)

    w -= LR * dw
    b -= LR * db

    if epoch % 100 == 0:
        loss = -np.mean(
            y_train * np.log(y_pred + 1e-9) +
            (1 - y_train) * np.log(1 - y_pred + 1e-9)
        )
        print(f"Epoch {epoch}, Loss: {loss:.4f}")

print("Training finished")

# -----------------------------
# TESTING
# -----------------------------
z_test = np.dot(X_test, w) + b
y_test_pred = sigmoid(z_test)
predictions = (y_test_pred > 0.5).astype(int)

accuracy = np.mean(predictions == y_test)
print("Test accuracy:", accuracy)