# AI Image Detector Project

This project implements a Deep Learning model designed to distinguish between real and AI-generated images. It utilizes a fine-tuned CLIP (Contrastive Language-Image Pre-training) model with a custom classification head.

## Project Structure

The project is organized into the following directories:

- `app/`: Contains the Gradio-based web application for easy interaction with the model.
- `model/`: Stores the trained model weights (`best_clip_ai_detector.pth`).
- `training/`: Contains Jupyter notebooks used for training the model and evaluating its performance, along with dataset resources.
- `requirements.txt`: Lists the Python dependencies required to run the project.

## Dataset

The model was trained using the DeepDetect 2025 dataset available on Kaggle:
[DeepDetect-2025](https://www.kaggle.com/datasets/ayushmandatta1/deepdetect-2025)

## Requirements

To run this project, you need Python installed along with the necessary libraries. You can install the dependencies using the following command:

```bash
pip install -r requirements.txt
```

## Usage

### Web Application
To launch the user interface for testing images:
1. Navigate to the `app/` directory.
2. Run the application script: `python app.py`
3. Open the provided local URL in your web browser.

### Training and Evaluation
To explore the training process or evaluate the model:
1. Navigate to the `training/` directory.
2. Open `clip-ai-image-detect.ipynb` to view the training pipeline.
3. Open `model_evaluation.ipynb` to see performance metrics and test results.
