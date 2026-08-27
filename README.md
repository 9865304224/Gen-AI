# CS4V48 – GenAI & LLM Laboratory

**Student Name:** Jagarnath Mali  
**Register Number:** 24CS0345  
**Department:** Department of Computer Science and Engineering  
**Institution:** Chennai Institute of Technology (Autonomous), Chennai  
**Affiliation:** Affiliated to Anna University, Chennai  
**Regulation:** CS4V48 – GenAI & LLM Laboratory  

---

## About

This repository contains the complete laboratory coursework, implementations, notebooks, and execution records for **CS4V48 – GenAI and LLM Laboratory** at Chennai Institute of Technology (Autonomous).

The curriculum systematically covers foundational and advanced paradigms in Generative Artificial Intelligence and Large Language Models, including:
- Pre-trained transformer foundation models for text generation and decoding strategies.
- In-context learning and prompt engineering paradigms (Zero-shot, Few-shot, Chain-of-Thought).
- Context-aware multi-turn conversational agents with stateful dialogue histories.
- Abstractive text summarization and extractive question-answering systems.
- Sentiment analysis and zero-shot NLI-based document classification.
- Dense vector retrieval and Retrieval-Augmented Generation (RAG) using vector databases (FAISS).
- AI-assisted code generation and automated debugging.
- Text-to-image synthesis using latent diffusion models (Stable Diffusion).
- Multimodal vision-language processing with cross-modal attention (BLIP captioning and VQA).
- Supervised fine-tuning (SFT) and transfer learning on domain-specific corpora using the Hugging Face Trainer API.
- End-to-end multimedia content generation pipelines orchestrating LLMs, diffusion, and Text-to-Speech (TTS).
- Model serving and deployment via interactive web interfaces (Gradio) and quantitative evaluation using standard NLP metrics (ROUGE).

---

## Experiments Index

| No. | Experiment Title | Model / Technique | Folder Link |
|:---:|:---|:---|:---:|
| **01** | **Text Generation Using Pre-Trained Foundation Models** | `gpt2` (Top-k / Top-p Sampling) | [Experiment-01](./Experiment-01/) |
| **02** | **Prompt Engineering Techniques For Content Generation, Reasoning And Task Automation** | `gpt2` (Zero-shot, Few-shot, Chain-of-Thought) | [Experiment-02](./Experiment-02/) |
| **03** | **Conversational AI Chatbot Using Transformer-Based Language Models** | `microsoft/DialoGPT-medium` | [Experiment-03](./Experiment-03/) |
| **04** | **Text Summarization And Question-Answering System Using Large Language Models** | `facebook/bart-large-cnn`, `distilbert-base-cased-distilled-squad` | [Experiment-04](./Experiment-04/) |
| **05** | **Sentiment Analysis And Document Classification Using Foundation Models** | `distilbert-base-uncased-finetuned-sst-2-english`, `facebook/bart-large-mnli` | [Experiment-05](./Experiment-05/) |
| **06** | **Retrieval-Augmented Generation (RAG) System Using Vector Databases** | `all-MiniLM-L6-v2`, `FAISS`, `google/flan-t5-base` | [Experiment-06](./Experiment-06/) |
| **07** | **AI-Powered Code Generation And Debugging Assistant** | `Salesforce/codegen-350M-mono` | [Experiment-07](./Experiment-07/) |
| **08** | **Image Generation Application Using Diffusion Models** | `runwayml/stable-diffusion-v1-5` | [Experiment-08](./Experiment-08/) |
| **09** | **Multimodal AI Application Integrating Text And Image Inputs** | `Salesforce/blip-image-captioning-base`, `Salesforce/blip-vqa-base` | [Experiment-09](./Experiment-09/) |
| **10** | **Fine-Tuning A Pre-Trained Language Model For A Domain-Specific Application** | `distilbert-base-uncased` + IMDB (Hugging Face Trainer) | [Experiment-10](./Experiment-10/) |
| **11** | **AI-Based Content Generation System For Text, Image And Multimedia Applications** | `google/flan-t5-base`, `stable-diffusion-v1-5`, `gTTS` | [Experiment-11](./Experiment-11/) |
| **12** | **Deployment And Evaluation Of A Generative AI Application Using Cloud-Based APIs And AI Frameworks** | `facebook/bart-large-cnn`, `Gradio`, `evaluate` (ROUGE) | [Experiment-12](./Experiment-12/) |

---

## Technologies & Frameworks Used

- **Programming Language:** Python 3.9+
- **Deep Learning Framework:** PyTorch (`torch`), Hugging Face `accelerate`
- **Transformers & Foundation Models:** Hugging Face `transformers`, `datasets`
- **Vector Search & Embeddings:** `sentence-transformers`, `faiss-cpu`
- **Generative Vision & Diffusion:** Hugging Face `diffusers` (Stable Diffusion)
- **Multimodal & Image Processing:** `Pillow` (PIL), `requests`
- **Audio & Speech Synthesis:** `gTTS` (Google Text-to-Speech)
- **Deployment & Web Interfaces:** `Gradio`
- **Evaluation & Metrics:** `evaluate`, `rouge_score`, `scikit-learn`
- **Development Environments:** Jupyter Notebook, Google Colab, Visual Studio Code

---

## Repository Structure

```text
CS4V48-GenAI-LLM-Lab/
│
├── README.md                          # Repository overview, student info, index table
├── requirements.txt                   # Complete Python dependencies
├── .gitignore                         # Git exclusion rules
├── .env.example                       # Template for optional API tokens
│
├── Experiment-01/                     # Ex 1: Text Generation with GPT-2
│   ├── README.md
│   ├── experiment_01.py
│   ├── experiment_01.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-02/                     # Ex 2: Prompt Engineering (Zero-shot, Few-shot, CoT)
│   ├── README.md
│   ├── experiment_02.py
│   ├── experiment_02.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-03/                     # Ex 3: Multi-turn Chatbot (DialoGPT)
│   ├── README.md
│   ├── experiment_03.py
│   ├── experiment_03.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-04/                     # Ex 4: Summarization (BART) & QA (DistilBERT)
│   ├── README.md
│   ├── experiment_04.py
│   ├── experiment_04.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-05/                     # Ex 5: Sentiment Analysis & Zero-Shot NLI
│   ├── README.md
│   ├── experiment_05.py
│   ├── experiment_05.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-06/                     # Ex 6: RAG System with FAISS & Flan-T5
│   ├── README.md
│   ├── experiment_06.py
│   ├── experiment_06.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-07/                     # Ex 7: Code Generation & Debugging (CodeGen)
│   ├── README.md
│   ├── experiment_07.py
│   ├── experiment_07.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-08/                     # Ex 8: Image Generation with Diffusion
│   ├── README.md
│   ├── experiment_08.py
│   ├── experiment_08.ipynb
│   └── outputs/
│       ├── sample_output.txt
│       └── generated_city.png
│
├── Experiment-09/                     # Ex 9: Multimodal Captioning & VQA (BLIP)
│   ├── README.md
│   ├── experiment_09.py
│   ├── experiment_09.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-10/                     # Ex 10: DistilBERT Fine-Tuning on IMDB
│   ├── README.md
│   ├── experiment_10.py
│   ├── experiment_10.ipynb
│   └── outputs/
│       └── sample_output.txt
│
├── Experiment-11/                     # Ex 11: Multi-Modal Content Generation (Text+Image+Audio)
│   ├── README.md
│   ├── experiment_11.py
│   ├── experiment_11.ipynb
│   └── outputs/
│       ├── sample_output.txt
│       ├── content_image.png
│       └── content_audio.mp3.txt
│
└── Experiment-12/                     # Ex 12: Gradio Deployment & ROUGE Evaluation
    ├── README.md
    ├── experiment_12.py
    ├── experiment_12.ipynb
    └── outputs/
        └── sample_output.txt
```

---

## How to Set Up and Run

### 1. Clone Repository
```bash
git clone https://github.com/cyberXjaggu/GEN-AI-LAB.git
cd GEN-AI-LAB
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU Setup Note:** For GPU acceleration (strongly recommended for Experiments 8, 10, and 11), ensure you have installed PyTorch with CUDA support matching your system drivers:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

### 4. Running an Experiment
Each experiment can be executed either as a standalone Python script or via Jupyter Notebook:

- **Via Python Script:**
  ```bash
  cd Experiment-01
  python experiment_01.py
  ```

- **Via Jupyter Notebook:**
  ```bash
  jupyter notebook
  # Open Experiment-01/experiment_01.ipynb and run all cells
  ```

### 5. Reviewing Outputs
Outputs and execution logs are archived inside the `outputs/` subdirectory within each individual experiment folder.

---

## Academic Verification & Record Checklist

Every experiment folder contains:
1. **AIM** – Concise statement of the technical objective.
2. **OBJECTIVE** – Conceptual and algorithmic goals.
3. **SOFTWARE REQUIREMENTS** – Python version, models, and third-party libraries.
4. **THEORY** – Detailed theoretical foundation matching the CIT curriculum.
5. **ALGORITHM** – Step-by-step procedural workflow.
6. **PROGRAM / CODE** – Clean, executable Python source code.
7. **SAMPLE INPUT** – Standardized laboratory test cases.
8. **SAMPLE OUTPUT** – Authoritative outputs and logs from the official manual.
9. **RESULT** – Summary conclusion of experimental findings.
10. **OUTPUT EVIDENCE** – Artifacts and sample logs stored in `outputs/`.
