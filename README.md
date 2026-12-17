# Quote Next Word Prediction using LSTM

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow) ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit) ![NLP](https://img.shields.io/badge/NLP-Next%20Word%20Prediction-purple)

## Live Demo

[![Launch Application](https://img.shields.io/badge/Launch%20Application-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://predictyournextword.streamlit.app/)

**Live Application:** https://predictyournextword.streamlit.app/

Experience the interactive Next Word Prediction application powered by Deep Learning, LSTM, Natural Language Processing (NLP), and Streamlit.

An end-to-end Natural Language Processing (NLP) project that uses a Long Short-Term Memory (LSTM) neural network to predict the next word in a sequence of text. The model learns language patterns from a collection of quotes and is integrated into an interactive Streamlit application for real-time inference.

## Features

- Next-word prediction using a trained LSTM neural network.
- Word-level tokenization and learned 50-dimensional word embeddings.
- Softmax-based prediction over 10,000 output classes.
- Interactive Streamlit interface with input validation.
- Cached loading of the trained model and preprocessing artifacts.
- Local inference without an external AI API.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| TensorFlow / Keras | Neural network and inference |
| NumPy | Numerical operations and prediction selection |
| Streamlit | Interactive web interface |
| Pickle | Serialization of tokenizer and sequence length |
| HDF5 / h5py | Saved model storage |

## Dataset

The included `quote_dataset.csv` contains **3,038 records** and two columns:

| Column | Description |
|---|---|
| `quote` | Text of the quotation |
| `Author` | Author attributed to the quotation |

The prediction task focuses on the quote text rather than author classification. The dataset is included for reference; it is not loaded by the inference application. The original dataset source and license have not been documented in the supplied files.

## Model Architecture

The saved Keras Sequential model has the following architecture:

| Layer | Output shape (excluding batch) | Parameters |
|---|---|---:|
| Input | (745,) | 0 |
| Embedding | (745, 50) | 500,000 |
| LSTM | (128,) | 91,648 |
| Dense (Softmax) | (10,000,) | 1,290,000 |
| **Total** | | **1,881,648** |

The embedding layer maps integer token IDs to dense vectors. The LSTM captures sequential context using its internal memory and gating mechanisms. The final dense layer produces a probability distribution over the output vocabulary.

### Training configuration

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Categorical cross-entropy |
| Metric | Accuracy |
| LSTM activation | tanh |
| Recurrent activation | sigmoid |
| Output activation | softmax |

These settings are recorded in the saved model. Training epochs, validation results and final accuracy are not included in the supplied artifacts.

## How It Works

```mermaid
flowchart TD
    A[User enters text] --> B[Saved tokenizer converts text to token IDs]
    B --> C[Pre-padding and truncation]
    C --> D[Embedding layer]
    D --> E[LSTM layer]
    E --> F[Dense softmax layer]
    F --> G[Argmax selects most probable token]
    G --> H[Tokenizer maps token ID to word]
    H --> I[Streamlit displays prediction]
```

The application loads the model, tokenizer and sequence-length metadata once using `st.cache_resource`. For each input, it tokenizes the text, prepares a fixed-length sequence, runs inference and converts the highest-scoring token back into a word.

## Project Structure

```text
NextWord_Prediction/
├── app.py                 # Streamlit application and inference logic
├── lstm_model.h5          # Trained LSTM model
├── tokenizer.pkl          # Saved Keras tokenizer
├── max_len.pkl            # Saved sequence-length metadata
├── quote_dataset.csv      # Quote dataset
├── requirements.txt      # Runtime dependencies
├── .gitignore             # Git exclusions
└── README.md              # Project documentation
```

## Getting Started

Python 3.12 is recommended for the local setup.

### 1. Clone the repository

```bash
git clone https://github.com/AbhinavGuptaaa/NextWord_Prediction.git
cd NextWord_Prediction
```

### 2. Create and activate a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

On Windows, activate with `.venv\Scripts\activate` instead.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Verify the inference input length

The supplied model declares an input length of 745, and `max_len.pkl` stores 745. The supplied application subtracts one from this value. To align inference with the saved model's declared input shape, use the following line in `predict_next_word`:

```python
sequence = pad_sequences([sequence], maxlen=model.input_shape[-1], padding='pre')
```

Ensure the saved model is named `lstm_model.h5`, as expected by `app.py`. Only load trusted model and pickle files.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Usage

1. Enter a sentence or partial quote, such as `life is a`.
2. Click **Predict Next Word**.
3. View the predicted word displayed by the application.

The example is illustrative; the actual predicted word depends on the trained model.

## Limitations

- Predictions reflect the vocabulary and language patterns learned from the quote dataset.
- Unseen words and unfamiliar sentence structures may reduce prediction quality.
- The application returns one highest-probability word rather than generating complete sentences.
- No verified test accuracy or benchmark results are available in the supplied files.
- The training notebook is not currently included in the supplied project files, limiting training reproducibility.

## Future Enhancements

- Compare SimpleRNN, LSTM, GRU and Transformer architectures.
- Display top-k word suggestions with confidence scores.
- Add multi-word text generation and temperature-based sampling.
- Expand the training dataset and evaluate accuracy and perplexity on held-out data.
- Publish the training notebook and pin dependency versions for reproducibility.
- Deploy the application on Streamlit Community Cloud.

## Author

**Abhinav Gupta**  

GitHub: [AbhinavGuptaaa](https://github.com/AbhinavGuptaaa)

---

Built as a deep learning and NLP project to explore sequential language modeling and practical model deployment.
