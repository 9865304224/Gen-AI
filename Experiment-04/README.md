# Experiment 04 – TEXT SUMMARIZATION AND QUESTION-ANSWERING SYSTEM USING LARGE LANGUAGE MODELS

**Course:** CS4V48 – GenAI & LLM Laboratory  
**Student Name:** Jagarnath Mali  
**Register Number:** 24CS0345  
**Department:** Computer Science and Engineering  
**Institution:** Chennai Institute of Technology (Autonomous)  

---

## Aim
To develop a text summarization system and a question-answering system using pre-trained Large Language Models (BART and DistilBERT).

## Objective
To understand abstractive summarization and extractive question-answering pipelines built on transformer encoder-decoder and encoder-only architectures respectively.

## Software Requirements
- Python 3.9 or above
- Hugging Face transformers library
- Pre-trained models: facebook/bart-large-cnn (summarization), distilbert-base-cased-distilled-squad (QA)
- Jupyter Notebook / VS Code

## Theory
Text summarization condenses a long passage into a shorter version while preserving its key information. Abstractive summarization models such as BART use an encoder-decoder transformer architecture: the encoder reads the full document and the decoder generates a new, fluent summary rather than merely extracting sentences.

Question-Answering (QA) systems extract or generate an answer to a natural-language question from a given context passage. Extractive QA models such as DistilBERT (fine-tuned on the SQuAD dataset) predict the start and end token positions of the answer span within the context passage using a classification head placed over the encoder outputs.

Both tasks are commonly exposed through the Hugging Face 'pipeline' API for rapid application development.

## Algorithm
1. Load the summarization pipeline with a pre-trained BART model.
2. Provide a long passage of text and generate a summary with defined min/max length.
3. Load the question-answering pipeline with a pre-trained DistilBERT-SQuAD model.
4. Provide a context passage and a natural-language question.
5. Run the QA pipeline to extract the answer span along with a confidence score.
6. Display the summary and the answer.

## Program / Code
```python
from transformers import pipeline

# ---------- Text Summarization ----------
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

article = """Generative AI refers to a class of artificial intelligence models capable of
producing new content such as text, images, audio, and video. Large Language Models (LLMs)
such as GPT and LLaMA are trained on massive text corpora and can perform a wide range of
natural language tasks including translation, summarization, and question answering. These
models are increasingly being deployed in industry applications ranging from customer support
to software development, transforming how humans interact with machines."""

summary = summarizer(article, max_length=45, min_length=20, do_sample=False)
print("Summary:\n", summary[0]["summary_text"])

# ---------- Question Answering ----------
qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

context = article
question = "What are Large Language Models trained on?"
answer = qa(question=question, context=context)

print("\nQuestion:", question)
print("Answer:", answer["answer"], "| Confidence:", round(answer["score"], 3))
```

## Sample Input
```text
Article about Generative AI and LLMs (see code) + Question: 'What are Large Language Models trained on?'
```

## Sample Output
```text
Summary:
Generative AI models produce new content such as text, images, audio and video.
Large Language Models are trained on massive text corpora and perform many NLP tasks.

Question: What are Large Language Models trained on?
Answer: massive text corpora | Confidence: 0.87
```

## Result
A text summarization system using BART and a question-answering system using DistilBERT-SQuAD were successfully developed and tested on sample text.

## Output Evidence
Official laboratory sample outputs, console logs, and generated artifacts are maintained in the [`outputs/`](./outputs/) directory.

Refer to [`outputs/sample_output.txt`](./outputs/sample_output.txt) for raw terminal output transcripts.
