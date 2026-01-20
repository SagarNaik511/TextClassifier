# Handwriting Classification

A machine learning project for classifying handwritten digits using TensorFlow/Keras and the MNIST dataset.

## Project Overview

This project implements a neural network model to recognize and classify handwritten digits (0-9). It uses the MNIST dataset for training and provides functionality for both model training and digit recognition from custom images.

## Features

- **Model Training**: Train a neural network on the MNIST dataset using TensorFlow/Keras
- **Digit Recognition**: Classify handwritten digits from images
- **Image Preprocessing**: Includes deskewing and centering for improved classification accuracy
- **Pre-trained Model**: Includes a trained model (`handwriting_model.h5`) ready for inference

## Project Structure

```
MLproject/
├── handwriting_classification.py   # Main training script
├── test_model.py                   # Model testing and inference script
├── test.py                         # Additional test utilities
├── handwriting_model.h5            # Pre-trained model weights
├── images/                         # Directory for test images
├── README.md                       # This file
└── .gitignore                      # Git ignore rules
```

## Requirements

- Python 3.7+
- TensorFlow/Keras
- NumPy
- OpenCV (cv2)
- Matplotlib

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd MLproject
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required dependencies:
```bash
pip install tensorflow numpy opencv-python matplotlib
```

## Usage

### Training the Model

Run the training script to train a new model:
```bash
python handwriting_classification.py
```

This will:
- Load the MNIST dataset
- Visualize sample training data
- Train a neural network with one hidden layer (128 neurons)
- Evaluate the model on test data
- Save the trained model as `handwriting_model.h5`

### Testing the Model

Use the test script to classify handwritten digits:
```bash
python test_model.py
```

This script provides functions for:
- Loading the pre-trained model
- Preprocessing images (deskewing, centering)
- Making predictions on custom images

## Model Architecture

The neural network consists of:
- **Input Layer**: Flattened 28x28 pixel images (784 inputs)
- **Hidden Layer**: 128 neurons with ReLU activation
- **Output Layer**: 10 neurons with softmax activation (one for each digit 0-9)

**Training Configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Metrics: Accuracy
- Epochs: 5

## Performance

Expected test accuracy: ~97-98% on MNIST dataset

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Feel free to submit pull requests or open issues for bugs and feature requests.
