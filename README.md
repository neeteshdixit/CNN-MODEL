# CNN Image Classification

A Convolutional Neural Network (CNN) project for image classification using TensorFlow/Keras.

## Project Overview

This project builds and trains a CNN model to classify images into multiple categories using data augmentation and regularization techniques.

## Features

- **Data Augmentation**: Rotation, zoom, shear, and shift transformations
- **CNN Architecture**: Multiple convolutional layers with batch normalization
- **Regularization**: L2 regularization and dropout for better generalization
- **Early Stopping**: Prevents overfitting with validation monitoring
- **Visualization**: Training history plots for accuracy and loss

## Dataset Structure

```
image data/
├── Anmol/          # Training data
└── Neetesh/        # Test/validation data
```

## Installation

```bash
pip install tensorflow numpy matplotlib
```

## Model Architecture

The CNN model consists of:
- **Input Layer**: 128×128×3 (RGB images)
- **Conv Block 1**: 32 filters, (3,3) kernel, BatchNormalization, MaxPooling
- **Conv Block 2**: 64 filters, (3,3) kernel, BatchNormalization, MaxPooling
- **Conv Block 3**: 64 filters, (3,3) kernel, BatchNormalization, MaxPooling
- **Dense Layers**: 128 units with Dropout(0.5), Output layer with softmax
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Categorical Crossentropy

## Usage

1. Organize your images in the `image data/` folder with subdirectories for each class
2. Run the notebook cells in order:
   - Cell 1: Import libraries
   - Cell 2: Data augmentation and model training
   - Cell 3: Predict on new images

## Files

- `Image.ipynb` - Main Jupyter notebook with all code
- `README.md` - This file
- `.gitignore` - Git ignore configuration

## Results

The model includes visualization of:
- Training vs validation accuracy
- Training vs validation loss
- Early stopping when validation loss plateaus

## Prediction

Use the `predict_image()` function to classify new images:

```python
from tensorflow.keras.preprocessing import image

def predict_image(image_path):
    img = image.load_img(image_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)
    class_index = np.argmax(predictions)
    class_name = list(train_data.class_indices.keys())[class_index]
    return class_name

# Example usage
result = predict_image(r"D:\CNN\image data\Anmol\image.jpg")
print(f"Predicted class: {result}")
```

## Author

CNN Image Classification Project

## License

MIT
