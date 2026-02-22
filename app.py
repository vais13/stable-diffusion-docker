import torch
from diffusers import StableDiffusionPipeline

model_id = "runwayml/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float32
)

pipe = pipe.to("cpu")

prompt = "A futuristic AI robot creating digital art, ultra realistic, 4k"

image = pipe(prompt, num_inference_steps=25).images[0]

image.save("ai_generated_image.png")

print("Image generated successfully!")