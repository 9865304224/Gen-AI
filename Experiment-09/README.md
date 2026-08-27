# Experiment 09 – MULTIMODAL AI APPLICATION INTEGRATING TEXT AND IMAGE INPUTS

**Course:** CS4V48 – GenAI & LLM Laboratory  
**Student Name:** Jagarnath Mali  
**Register Number:** 24CS0345  
**Department:** Computer Science and Engineering  
**Institution:** Chennai Institute of Technology (Autonomous)  

---

## Aim
To develop a multimodal AI application that processes both text and image inputs using a pre-trained vision-language model (BLIP) to perform image captioning and visual question answering.

## Objective
To understand how multimodal foundation models jointly encode visual and textual information into a shared representation space to perform cross-modal tasks.

## Software Requirements
- Python 3.9 or above
- Hugging Face transformers, Pillow libraries
- Pre-trained model: Salesforce/blip-image-captioning-base, Salesforce/blip-vqa-base
- Jupyter Notebook / VS Code

## Theory
Multimodal AI systems combine information from more than one modality — such as text and image — to perform tasks that neither modality could solve alone. Vision-language models like BLIP (Bootstrapped Language-Image Pre-training) use a vision encoder (typically a Vision Transformer) to convert an image into a sequence of visual features, and a text encoder/decoder to process language.

These visual and textual representations are fused (often via cross-attention layers) into a joint embedding space, enabling tasks such as image captioning (generating a text description of an image) and Visual Question Answering — VQA (answering a natural-language question about the content of an image).

Multimodal models power applications such as accessibility tools (image descriptions for the visually impaired), content moderation, and interactive visual assistants.

## Algorithm
1. Load a pre-trained BLIP model and processor for image captioning.
2. Load an input image using PIL.
3. Pass the image through the processor and model to generate a caption.
4. Load a BLIP-VQA model and processor.
5. Provide the same image along with a natural-language question.
6. Generate and display the answer produced by the model.

## Program / Code
```python
from transformers import BlipProcessor, BlipForConditionalGeneration, BlipForQuestionAnswering
from PIL import Image
import requests

# Load sample image
image_url = "https://images.unsplash.com/photo-1519125323398-675f0ddb6308"
raw_image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")

# ---------- Image Captioning ----------
cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
cap_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

inputs = cap_processor(raw_image, return_tensors="pt")
caption_ids = cap_model.generate(**inputs, max_new_tokens=30)
caption = cap_processor.decode(caption_ids[0], skip_special_tokens=True)
print("Generated Caption:", caption)

# ---------- Visual Question Answering ----------
vqa_processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
vqa_model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

question = "What animal is in the picture?"
vqa_inputs = vqa_processor(raw_image, question, return_tensors="pt")
answer_ids = vqa_model.generate(**vqa_inputs)
answer = vqa_processor.decode(answer_ids[0], skip_special_tokens=True)
print("Question:", question)
print("Answer:", answer)
```

## Sample Input
```text
Image of a dog in a field (URL) + Question: 'What animal is in the picture?'
```

## Sample Output
```text
Generated Caption: a dog running through a grassy field
Question: What animal is in the picture?
Answer: dog
```

## Result
A multimodal AI application integrating text and image inputs was successfully developed using the BLIP model, performing both image captioning and visual question answering.

## Output Evidence
Official laboratory sample outputs, console logs, and generated artifacts are maintained in the [`outputs/`](./outputs/) directory.

Refer to [`outputs/sample_output.txt`](./outputs/sample_output.txt) for raw terminal output transcripts.
