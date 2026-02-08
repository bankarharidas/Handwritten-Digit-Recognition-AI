import numpy as np
from sklearn.neural_network import MLPClassifier
import joblib
import os
import urllib.request
import gzip

def load_mnist(save_dir='.'):
    """
    Download and load MNIST dataset manually from a reliable mirror.
    """
    base_url = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz"
    ]
    
    data = {}
    
    print("Checking/Downloading MNIST dataset...")
    for file in files:
        filepath = os.path.join(save_dir, file)
        if not os.path.exists(filepath):
            print(f"Downloading {file}...")
            try:
                urllib.request.urlretrieve(base_url + file, filepath)
            except Exception as e:
                print(f"Error downloading {file}: {e}")
                print("Trying backup mirror...")
                backup_url = "http://yann.lecun.com/exdb/mnist/"
                urllib.request.urlretrieve(backup_url + file, filepath)

    print("Loading data into memory...")
    
    # Load function helper
    def load_images(filename):
        with gzip.open(filename, 'rb') as f:
            # Skip header: magic(4) + count(4) + rows(4) + cols(4) = 16 bytes
            f.read(16)
            buf = f.read()
            # Dimensions: N x 28 x 28
            data = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
            data = data / 255.0  # Normalize
            return data.reshape(-1, 784) # Flatten to (N, 784)

    def load_labels(filename):
        with gzip.open(filename, 'rb') as f:
            # Skip header: magic(4) + count(4) = 8 bytes
            f.read(8)
            buf = f.read()
            return np.frombuffer(buf, dtype=np.uint8)

    X_train = load_images(os.path.join(save_dir, "train-images-idx3-ubyte.gz"))
    y_train = load_labels(os.path.join(save_dir, "train-labels-idx1-ubyte.gz"))
    X_test = load_images(os.path.join(save_dir, "t10k-images-idx3-ubyte.gz"))
    y_test = load_labels(os.path.join(save_dir, "t10k-labels-idx1-ubyte.gz"))
    
    return (X_train, y_train), (X_test, y_test)

def train():
    try:
        (X_train, y_train), (X_test, y_test) = load_mnist()
        
        print(f"Data loaded. Training samples: {X_train.shape[0]}")

        print("Training MLP Classifier (this may take 1-2 minutes)...")
        # MLP with 2 hidden layers (128, 64)
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size='auto',
            learning_rate='constant',
            max_iter=50, 
            verbose=True,
            random_state=1
        )
        
        model.fit(X_train, y_train)

        print("Evaluating model...")
        score = model.score(X_test, y_test)
        print(f"Test accuracy: {score}")

        print("Saving model...")
        joblib.dump(model, 'digit_model.pkl')
        print("Model saved as digit_model.pkl")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == '__main__':
    train()
