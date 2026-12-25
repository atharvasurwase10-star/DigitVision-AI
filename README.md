# DigitVision AI – Handwritten Digit Recognition
## Live Demo

[Launch DigitVision AI](https://digitvision-ai-5rybayf6dyww8w5d3hahwm.streamlit.app/)

Try handwritten digit recognition using optimized
CNN and LSTM models through an interactive web application.

An end-to-end deep learning application for handwritten digit recognition using optimized Convolutional Neural Networks (CNN) and Recurrent Neural Networks (LSTM), developed using PyTorch and deployed through an interactive Streamlit interface.

## Project Overview

DigitVision AI classifies handwritten digits from 0 to 9 using two independently trained deep learning architectures. The project investigates the effectiveness of spatial and sequential feature extraction for image classification.

## Key Features

- Interactive handwritten digit drawing canvas
- Custom image upload and recognition
- CNN and LSTM-based classification
- Side-by-side model predictions
- Prediction confidence and probability visualization
- Center-of-mass image preprocessing
- Model performance dashboard
- Hyperparameter and architectural experiment analysis
- Per-class performance comparison

## Model Performance

| Metric | Optimized CNN | Optimized RNN |
|---|---:|---:|
| Test Accuracy | 99.39% | 98.84% |
| Validation Accuracy | 99.20% | 98.78% |
| Correct Predictions | 9,939 | 9,884 |
| Incorrect Predictions | 61 | 116 |
| Training Epochs | 10 | 10 |

Both models successfully exceeded the target accuracy of 95%.

## Dataset

The project uses the MNIST handwritten digit dataset.

- Total images: 70,000
- Training images: 54,000
- Validation images: 6,000
- Testing images: 10,000
- Image dimensions: 28 × 28 pixels
- Number of classes: 10
- Image type: Grayscale

## Model Architectures

### Convolutional Neural Network (CNN)

- Three convolutional layers
- Batch normalization
- ReLU activation
- Max pooling
- Fully connected layers
- Dropout regularization: 0.3
- Adam optimizer
- Learning rate: 0.0005
- Cross-entropy loss

### Recurrent Neural Network (LSTM)

- Two LSTM layers
- Hidden size: 256
- Sequence length: 28
- Input features: 28
- Fully connected classification layers
- Dropout regularization: 0.3
- Adam optimizer
- Learning rate: 0.001
- Cross-entropy loss

## Image Preprocessing

The custom preprocessing pipeline improves compatibility between user-generated images and the MNIST dataset through:

1. Grayscale conversion
2. Contrast enhancement
3. Background inversion
4. Noise removal
5. Bounding box cropping
6. Aspect-ratio-preserving resizing
7. Gaussian smoothing
8. Center-of-mass alignment
9. Pixel normalization

## Hyperparameter Optimization

Eight controlled experiments were conducted to evaluate the impact of:

- Learning rate
- Dropout rate
- Number of convolutional layers
- LSTM hidden size
- Number of recurrent layers

Final models were selected based on validation accuracy.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | Pillow, SciPy |
| Data Analysis | NumPy, Pandas |
| Model Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| GPU Acceleration | NVIDIA CUDA |
| Development | JupyterLab, Git, GitHub |

## Project Structure

```text
DigitVision-AI/
├── Digit_Classification.ipynb
├── app.py
├── model.py
├── utils.py
├── models/
│   ├── final_cnn.pth
│   ├── final_rnn.pth
│   └── model_config.json
├── results/
├── custom_digits/
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/atharvasurwase10-star/DigitVision-AI.git
cd DigitVision-AI
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

Open the application at http://localhost:8501.

## Results and Conclusion

The optimized CNN achieved a test accuracy of 99.39%, outperforming the optimized LSTM, which achieved 98.84%.

The CNN demonstrated stronger classification performance through spatial feature extraction, while the LSTM successfully recognized handwritten digits by processing image rows as sequential data.

Both models demonstrate the effectiveness of deep learning for handwritten digit recognition.

## Future Improvements

- Real-time camera-based digit recognition
- Multi-digit recognition
- Extended handwritten character classification
- Data augmentation for improved generalization
- ONNX model optimization
- REST API integration
- Mobile application integration

## Developer

**Atharva Surwase**

Artificial Intelligence and Data Science

GitHub: https://github.com/atharvasurwase10-star
