# AI Agent - LSTM Sequence Prediction System

This repository contains the end-to-end implementation for the LSTM-Based Sequence Prediction System assignment. 

**Student:** Lawanya Talodhikar  
**PRN:** 202301040012

## Project Objective
Develop a Deep Learning LSTM model capable of Text Prediction (Next Word) using a subset of the IMDB dataset, and deploy it using a modern, industry-relevant AI orchestration approach: **n8n AI Agent Workflow powered by Ollama Llama 3.2**.

## Architecture & Components

1. **Custom LSTM Sequence Predictor (`train_lstm.py`):**
   - Preprocesses the text dataset and Tokenizes the words.
   - Builds a Sequential `Embedding -> LSTM -> Dense` network.
   - Saves the trained model weights as `lstm_next_word_model.h5`.

2. **FastAPI Model Serving (`lstm_api.py`):**
   - A lightweight API service running on port 8081.
   - Exposes a POST `/predict` endpoint that validates context and fetches the next word via the trained model.

3. **Orchestration & AI Agent Deployment (`n8n` & Ollama):**
   - Contained in `docker-compose.yml`.
   - Spins up both an automated trigger-based AI Agent via n8n and an independent Ollama instance holding the `llama3.2` model.
   - **`n8n_workflow.json`**: An export of the workflow pipeline where the logical agent acts as the brain (Llama) and queries the Custom LSTM Predictor via an HTTP Request Tool when sequence prediction is requested.

## Prerequisites
- Python 3.9+
- Docker & docker-compose

## How to Run

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the LSTM Model:**
   ```bash
   python train_lstm.py
   ```

3. **Launch the FastAPI Predictor Endpoint:**
   ```bash
   python lstm_api.py
   ```
   *(Keep this running in the background).*

4. **Spin up n8n and Ollama Containers:**
   In a new terminal window, execute:
   ```bash
   docker-compose up -d
   ./setup_ollama.sh
   ```

5. **Interact via the n8n Workflow:**
   - Navigate to `http://localhost:5678`
   - Import the `n8n_workflow.json` file.
   - Start the interactive chat interface side-panel, provide a sentence, and request for Next-Word text prediction.

## File Hierarchy
- `IMDB Dataset 2.csv`: The movie dataset used to train the language contexts.
- `train_lstm.py`: LSTM network script.
- `lstm_api.py`: FastAPI application interface.
- `docker-compose.yml`: Contains the system blueprint for deployment.
- `setup_ollama.sh`: Pulls the required AI model to docker.
- `n8n_workflow.json`: The node structure configurations.
- `generate_doc.py`: Generates the properly formatted Word doc submission.
- `lstm_assignment_report.md`: Detailed math model documentation for LSTM gates.
