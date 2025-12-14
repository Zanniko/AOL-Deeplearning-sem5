# Model Training and Evaluation

This directory contains the resources and notebooks used for training, validating, and evaluating the AI Image Detector model.

## Contents

- `clip-ai-image-detect.ipynb`: The primary Jupyter notebook for training the model. It covers data loading, model definition, the training loop, and saving the best model weights.
- `model_evaluation.ipynb`: A notebook dedicated to evaluating the trained model. It loads the saved weights, runs inference on a test dataset, and visualizes the results (confusion matrices, probability distributions).
- `NanoBanana/`: A directory containing the test dataset used for evaluation.
- `plot/`: A directory where generated plots and evaluation metrics are saved.

## Workflow

1. **Training**: The training process utilizes the CLIP architecture. Run `clip-ai-image-detect.ipynb` to retrain the model or experiment with hyperparameters.
2. **Evaluation**: After training, use `model_evaluation.ipynb` to assess performance on new data. This notebook generates visualizations to help analyze the model's accuracy and confidence.

## Note

Ensure that the path to the model weights in the notebooks corresponds to the actual location of your trained model file (typically in the `../model/` directory).
