# Experiment 08 – IMAGE GENERATION APPLICATION USING DIFFUSION MODELS

**Course:** CS4V48 – GenAI & LLM Laboratory  
**Student Name:** Jagarnath Mali  
**Register Number:** 24CS0345  
**Department:** Computer Science and Engineering  
**Institution:** Chennai Institute of Technology (Autonomous)  

---

## Aim
To implement an image generation application using a pre-trained Diffusion Model (Stable Diffusion) that synthesises images from text prompts.

## Objective
To understand the working principle of diffusion-based generative models — the forward noising process and the reverse denoising process — and to use them for text-to-image generation.

## Software Requirements
- Python 3.9 or above
- diffusers, transformers, torch, accelerate libraries
- Pre-trained model: runwayml/stable-diffusion-v1-5
- GPU-enabled environment (Google Colab with GPU runtime recommended)

## Theory
Diffusion models are generative models that learn to reverse a gradual noising process. During training, Gaussian noise is progressively added to real images over many timesteps (forward process) until the image becomes pure noise. The model — typically a U-Net — is trained to predict and remove this noise at each timestep (reverse process).

At inference time, the model starts from pure random noise and iteratively denoises it, step by step, guided by a text prompt encoded via a text encoder (e.g., CLIP), gradually 'sculpting' a coherent image that matches the prompt's description. This is the mechanism behind text-to-image models such as Stable Diffusion, DALL-E 2, and Imagen.

Diffusion models currently produce state-of-the-art image quality and diversity, outperforming earlier GAN-based approaches in many benchmarks, though they can be compared against GAN architectures for speed versus quality trade-offs.

## Algorithm
1. Load the pre-trained Stable Diffusion pipeline onto the GPU.
2. Define a descriptive text prompt for the desired image.
3. Set the number of inference (denoising) steps and guidance scale.
4. Run the pipeline: start from random noise and iteratively denoise conditioned on the prompt.
5. Retrieve and save/display the final generated image.
6. Experiment with different prompts and guidance-scale values to observe quality changes.

## Program / Code
```python
import os
from diffusers import StableDiffusionPipeline
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype
)
pipe = pipe.to(device)

prompt = "A futuristic city skyline at sunset, digital art, highly detailed"

image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

os.makedirs("outputs", exist_ok=True)
image.save("outputs/generated_city.png")
print("Image generated and saved as outputs/generated_city.png")
```

## Sample Input
```text
prompt = "A futuristic city skyline at sunset, digital art, highly detailed"
```

## Sample Output
```text
Image generated and saved as generated_city.png
(A 512x512 PNG image showing a futuristic city skyline with warm sunset lighting is produced and saved to disk.)
```

## Result
An image generation application using the Stable Diffusion diffusion model was successfully implemented, generating a realistic image from a given text prompt.

## Output Evidence
Official laboratory sample outputs, console logs, and generated artifacts are maintained in the [`outputs/`](./outputs/) directory.

> **Visual Output Note:** The generated 512x512 image `generated_city.png` is stored in the `outputs/` directory.

Refer to [`outputs/sample_output.txt`](./outputs/sample_output.txt) for raw terminal output transcripts.
