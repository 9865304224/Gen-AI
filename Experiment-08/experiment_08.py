"""
CS4V48 - GenAI and LLM Laboratory
Experiment 08 - IMAGE GENERATION APPLICATION USING DIFFUSION MODELS
Student: Jagarnath Mali (24CS0345)
Chennai Institute of Technology (Autonomous)
"""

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
