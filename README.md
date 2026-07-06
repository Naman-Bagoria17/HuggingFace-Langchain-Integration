# 🦜 Hugging Face + LangChain Integration

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1%20%2F%200.2-green.svg?logo=chainlink&logoColor=white)](https://github.com/langchain-ai/langchain)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-yellow.svg)](https://huggingface.co/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-red.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive, end-to-end Generative AI application demonstrating the integration of **Hugging Face** models with **LangChain**. It features a Streamlit web application that can extract and summarize content from YouTube videos or web pages, as well as a Jupyter Notebook containing detailed developer experiments for chat models, prompts, chains, and embedding models.

---

## 📖 Table of Contents
1. [Project Overview](#-project-overview)
2. [Key Concepts](#%EF%B8%8F-key-concepts)
3. [Key Features](#-key-features)
4. [Repository Structure](#-repository-structure)
5. [File Purposes](#-file-purposes)
6. [Application Workflow](#-application-workflow)
7. [Technologies Used](#-technologies-used)
8. [Comparing Integration Methods](#-comparing-integration-methods)
9. [Installation & Setup](#-installation--setup)
10. [How to Run](#-how-to-run)
11. [Example Usage](#-example-usage)
12. [Future Improvements](#-future-improvements)
13. [Contributing](#-contributing)
14. [License](#-license)

---

## 🔍 Project Overview

This repository demonstrates how to integrate Hugging Face's extensive repository of open-source models with LangChain to build Generative AI pipelines. The project is split into two primary components:
1. **Streamlit Summarization Web Application (`app.py`)**: A user-friendly web interface that leverages LangChain's document loaders (`YoutubeLoader`, `WebBaseLoader`) and the `ChatHuggingFace` wrapper around the `deepseek-ai/DeepSeek-R1-0528` serverless API to summarize large web and video contents in about 300 words.
2. **Developer Experiments (`experiemnts.ipynb`)**: A playground notebook showcasing how to write structured prompt templates, run classic and modern LangChain execution chains, generate sentence embeddings locally using BGE, and perform raw inference using Hugging Face's hub client.

---

## 🛠️ Key Concepts

### What is Hugging Face?
[Hugging Face](https://huggingface.co/) is the leading hub and platform for machine learning and open-source models. It hosts thousands of state-of-the-art pre-trained models for Natural Language Processing (NLP), Computer Vision, Audio, and Multimodal tasks. Hugging Face also provides tools such as the `transformers` library, tokenizers, datasets, and a Serverless Inference API to deploy and run models effortlessly.

### What is LangChain?
[LangChain](https://github.com/langchain-ai/langchain) is an open-source framework designed to orchestrate Large Language Models (LLMs) into applications. It provides standard interfaces for chaining together different components such as prompts, models, memory, document loaders, vector stores, and output parsers. 

By using the **`langchain_huggingface`** partner package, developers can seamlessly load Hugging Face endpoints and local models and integrate them into LangChain chains using the LangChain Expression Language (LCEL).

### Purpose of Hugging Face Inference APIs & Open-Source Models
Running state-of-the-art open-source LLMs locally requires substantial GPU and memory resources. The **Hugging Face Inference API** solves this by providing a serverless endpoint to run these models on Hugging Face's infrastructure. It allows developers to:
- Test and run models with zero setup.
- Swap models easily by updating their repository ID.
- Access high-performance, cost-effective inference without configuring servers.

---

## ✨ Key Features

* **YouTube Transcript Summarization**: Automatically extracts video transcripts (with English and Hindi language support) using `YoutubeLoader` and produces a structured summary.
* **Web Page Content Extraction**: Fetches and parses general website content using `WebBaseLoader` with custom User-Agent headers to bypass bot detection.
* **Serverless Model Execution**: Integrates with the `deepseek-ai/DeepSeek-R1-0528` model via `HuggingFaceEndpoint` and standardizes input/output structure using `ChatHuggingFace`.
* **Interactive Web Interface**: Streamlit UI with input validation, loaders, error tracking, and a sidebar for API key security.
* **Local Embedding Generation**: Notebook demonstrates generating dense vector embeddings locally using the BAAI BGE model (`BAAI/bge-small-en`).
* **Structured Prompts**: Demonstrates the use of `ChatPromptTemplate` and `PromptTemplate` to guide model outputs step by step.

---

## 📁 Repository Structure

```text
.
├── .env                  # Configuration file for API keys (e.g., HF_TOKEN)
├── .gitignore            # Git exclusion patterns
├── LICENSE               # MIT License
├── README.md             # Project documentation
├── app.py                # Streamlit web application for text summarization
├── experiemnts.ipynb     # Jupyter Notebook containing code experiments
└── requirements.txt      # Python dependencies list
```

---

## 📝 File Purposes

### `app.py`
The frontend application built with Streamlit. It manages the user interface, validates user inputs (URLs and API tokens), dynamically determines the loader type based on the URL provided (YouTube vs. general website), runs the document parsing, builds a LangChain Expression Language (LCEL) summarization chain, and prints the generated summary.

### `experiemnts.ipynb`
A developer-focused Jupyter Notebook showing:
* How to initialize and execute queries via `HuggingFaceEndpoint` using `deepseek-ai/DeepSeek-R1-0528`.
* How to wrap text endpoints into conversational interfaces using `ChatHuggingFace`.
* Prompt formatting with `PromptTemplate` and invocation utilizing `LLMChain` or pipe (`|`) operators.
* How to run the local Hugging Face embedding model (`HuggingFaceBgeEmbeddings` with `BAAI/bge-small-en` on CPU).
* How to use the raw `InferenceClient` directly from the `huggingface_hub` package.

### `requirements.txt`
Specifies the exact Python libraries required to run both the Streamlit app and the notebook successfully. It includes core libraries like `streamlit`, `langchain`, `langchain-huggingface`, `sentence-transformers`, and scrapers/parsers like `youtube-transcript-api`, `pytube`, and `unstructured`.

---

## 🔄 Application Workflow

```mermaid
graph TD
    A[User Input: URL & HF API Key] --> B{App detects URL type}
    B -- YouTube Link --> C[YoutubeLoader extracts transcript]
    B -- Webpage Link --> D[WebBaseLoader extracts text with Chrome User-Agent]
    C --> E[Extract raw text from Document objects]
    D --> E
    E --> F[Format raw text into ChatPromptTemplate]
    F --> G[Pass prompt to ChatHuggingFace wrapper]
    G --> H[HuggingFaceEndpoint calls Serverless Inference API]
    H --> I[DeepSeek-R1 Model generates response]
    I --> J[StrOutputParser parses response to clean text]
    J --> K[Render summary to user in Streamlit UI]
```

1. **User Prompt / Input**: The user provides a YouTube or webpage URL and inputs their Hugging Face API token in the Streamlit sidebar.
2. **LangChain Formatting & Loading**:
   - The app loads the URL content. YouTube transcripts are fetched with support for English and Hindi; general web pages are fetched mimicking a standard web browser request using headers.
   - The loaded text is formatted into a `ChatPromptTemplate` instructing the model to generate a 300-word summary.
3. **Hugging Face Model Processing**: The prompt is routed via a LangChain chain (`prompt | chat | StrOutputParser()`). The wrapper triggers an API call to the Hugging Face serverless endpoint running the `deepseek-ai/DeepSeek-R1-0528` model.
4. **Response Delivery**: The model computes the output text, which is parsed by `StrOutputParser()` and rendered as a successful markdown block in the web app.

---

## 💻 Technologies Used

- **Python**: Core programming language.
- **Streamlit**: Light-weight library to create web interfaces.
- **LangChain Core (`langchain-core`)**: Provides base components like prompt templates and output parsers.
- **LangChain Hugging Face (`langchain-huggingface`)**: The official partner package wrapping Hugging Face endpoints and LLMs.
- **LangChain Community (`langchain-community`)**: Holds loaders like `YoutubeLoader` and `WebBaseLoader`, and embedding libraries.
- **Hugging Face Hub (`huggingface_hub`)**: Powers the serverless API communication client.
- **Sentence-Transformers (`sentence-transformers`)**: Library for computing high-quality text embeddings locally.
- **Jupyter (`ipykernel`)**: Jupyter notebook runtime for experiments.
- **Python-dotenv (`python-dotenv`)**: Loads environment variables from the `.env` file.

---

## 📊 Comparing Integration Methods

| Feature | Hugging Face Inference API | Local Hugging Face Models | LangChain Integration Wrapper |
| :--- | :--- | :--- | :--- |
| **Execution Location** | Cloud (Hugging Face servers) | Local hardware (CPU/GPU) | Either (depends on base model configuration) |
| **Compute Overhead** | Zero local overhead | High local RAM, VRAM, and CPU/GPU usage | Abstracted; overhead depends on execution mode |
| **API Token Required** | Yes (`HF_TOKEN`) | No (except for private/gated models) | Depends on the underlying model provider |
| **Example Class** | `huggingface_hub.InferenceClient` | `transformers.Pipeline` | `HuggingFaceEndpoint`, `HuggingFaceBgeEmbeddings` |
| **Ideal For** | Quick prototyping, hosting large models, serverless testing. | Offline execution, privacy-sensitive workloads, lightweight model running. | Structuring agents, chains, RAG pipelines, and unified interface management. |

---

## 📥 Installation & Setup

Follow these steps to set up the project locally:

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/HF-LangchainInteg.git
cd HF-LangchainInteg
```

### 2. Create a Virtual Environment
It is recommended to use Python 3.10+ and a virtual environment:
```bash
# Create the environment
python -m venv venv

# Activate the environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ⚙️ Environment Configuration

To run experiments in the Jupyter notebook without entering your API key manually every time, configure your credentials inside a `.env` file:

1. Create a `.env` file in the root directory (if it does not exist).
2. Add your Hugging Face Access Token (you can generate one from your [Hugging Face Settings -> Tokens page](https://huggingface.co/settings/tokens)):
   ```env
   HF_TOKEN="your_huggingface_api_token_here"
   ```

*Note: The Streamlit application allows you to enter your token directly in the UI sidebar, but it can also fetch it from memory or defaults.*

---

## 🚀 How to Run

### Run the Streamlit Application
Start the Streamlit server to open the web application in your browser:
```bash
streamlit run app.py
```
This will start a local server, usually running at `http://localhost:8501`.

### Run the Jupyter Notebook Experiments
To run the notebook and experiment with models locally:
```bash
# Launch Jupyter Notebook
jupyter notebook
```
Then select and open the **`experiemnts.ipynb`** file. Alternatively, you can open the project folder in VS Code and run the notebook cells directly with the Jupyter extension.

---

## 📝 Example Usage

### Summarization Example:
1. Open the Streamlit App.
2. Enter your Hugging Face API key in the sidebar.
3. Paste a YouTube URL (e.g., `https://www.youtube.com/watch?v=dQw4w9WgXcQ`) or a Wikipedia URL (e.g., `https://en.wikipedia.org/wiki/Artificial_intelligence`).
4. Click **Summarize the Content from YT or Website**.
5. The application will fetch the transcript/text, run it through the DeepSeek LLM, and output a concise summary.

### Local Embeddings Example (Notebook):
```python
from langchain_community.embeddings import HuggingFaceBgeEmbeddings

model_name = "BAAI/bge-small-en"
model_kwargs = {"device": "cpu"}
encode_kwargs = {"normalize_embeddings": True}

hf = HuggingFaceBgeEmbeddings(
    model_name=model_name, 
    model_kwargs=model_kwargs, 
    encode_kwargs=encode_kwargs
)

embedding = hf.embed_query("Hugging Face integration with LangChain is powerful!")
print(embedding[:5])  # Prints the first 5 dimensions of the dense vector
```

---

## 🔮 Future Improvements

- [ ] **Document Chunking & Text Splitting**: Implement `RecursiveCharacterTextSplitter` to handle long articles or videos that exceed the model's token limits.
- [ ] **Multi-lingual Summary Support**: Translate outputs into different target languages dynamically.
- [ ] **Vector Database Integration**: Add local database support (e.g., FAISS or Chroma) to allow semantic search and Q&A over the loaded document pages rather than just summarization.
- [ ] **Local Model Execution**: Allow running lightweight models locally (e.g., via Ollama or HuggingFacePipeline) when an API key is not available.

---

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:
1. Fork the repository.
2. Create a new branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
