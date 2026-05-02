# Impacted Teeth AI Diagnostic System (NextGen Diagnostics AI)

A professional-grade dental AI diagnostic platform capable of analyzing 3D CBCT scans and 2D Panoramic X-Rays to detect impacted third molars (wisdom teeth).

## Overview

This project provides an end-to-end medical AI solution, featuring:
1. **Deep Learning Model**: A custom 3D Convolutional Neural Network (`ImpactedTeethNet`) trained to classify teeth based on specific clinical parameters.
2. **REST API backend**: A FastAPI server for serving the model and handling inference requests.
3. **Web Interface**: A high-fidelity, secure medical UI that allows clinicians to upload X-ray images, view automated diagnostic insights, track patient history, and export professional PDF reports.

## Clinical Parameters Analyzed

The AI model assesses three primary diagnostic criteria:
- **Spatial Position (Winter's Angulation)**: Vertical, Mesioangular, Horizontal, Distoangular
- **Ramus Relationship (Pell & Gregory Class)**: Class I, Class II, Class III
- **Depth (Pell & Gregory Position)**: Position A, Position B, Position C

## Project Structure

- `ai_model.py`: Script to download real-world datasets from Google Drive, define the `CBCTDataset` and `ImpactedTeethNet` architectures, and train the 3D CNN model. Saves weights to `impacted_teeth_net.pth`.
- `server.py`: FastAPI server that loads the trained model weights and exposes a `/analyze` endpoint for scan inference.
- `index.html` / `app.js` / `styles.css`: The frontend web application featuring a modern glassmorphism design, image upload, dynamic bounding box visualization, and clinical alert generation.
- `requirements.txt`: Python dependencies.

## Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure you have PyTorch installed appropriately for your system, with CUDA support if a GPU is available).*

2. **Train the Model (Optional):**
   If you want to train the model from scratch and download the datasets from Google Drive:
   ```bash
   python ai_model.py
   ```
   *This will create the `data/` folder, download datasets, and output `impacted_teeth_net.pth`.*

3. **Run the API Server:**
   Start the FastAPI backend to handle model inferences:
   ```bash
   python server.py
   ```
   *The server will run at `http://0.0.0.0:8001`.*

4. **Launch the Web UI:**
   Open `index.html` in your web browser. Upload a DICOM, JPEG, or PNG file to see the AI analysis in action.

## Features

- **Automated Diagnosis**: Extracts spatial context, orientation, and angulation to provide a confidence score and classification.
- **Risk Assessment**: Evaluates the severity (e.g., Simple Extraction vs. High Risk Extraction / IAN Risk) based on the combined Pell & Gregory classifications.
- **Dynamic UI**: Responsive dashboard with recent scan history and local state management.
- **Report Generation**: Export findings to PDF.

## Disclaimer

This software is for educational and research purposes only. It is not intended for use in the diagnosis of disease or other conditions, or in the cure, mitigation, treatment, or prevention of disease. Always consult a qualified dental professional or oral and maxillofacial surgeon.
# AI-Powered-Impacted-Tooth-Detection
