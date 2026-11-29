import os
import torch
from dotenv import load_dotenv
from PIL import Image, ImageOps
from diffusers import (
    StableDiffusionImg2ImgPipeline,
    DPMSolverMultistepScheduler
)

# ============================================================
# 1. ENVIRONMENT SETTINGS
# ============================================================
load_dotenv()

DEFAULT_MODEL_ID = os.getenv("IMG2IMG_MODEL_ID", "runwayml/stable-diffusion-v1-5")
HF_TOKEN = os.getenv("HF_TOKEN")


# ============================================================
# 2. IMAGE VARIATION PIPELINE
# ============================================================
class ImageVariationPipeline:
    def __init__(self, model_id=DEFAULT_MODEL_ID):
        """
        Load a Stable Diffusion image-to-image pipeline.
        GPU is strongly recommended.
        """
        self.model_id = model_id

        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        print("Loading image-to-image model:", self.model_id)
        print("Execution device:", self.device)

        loading_arguments = {
            "torch_dtype": self.dtype,
            "use_safetensors": True
        }
        if HF_TOKEN:
            loading_arguments["token"] = HF_TOKEN

        self.pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
            self.model_id,
            **loading_arguments
        )

        # A fast, high-quality scheduler.
        self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            self.pipeline.scheduler.config
        )

        if self.device == "cuda":
            self.pipeline.to("cuda")
            self.pipeline.enable_attention_slicing()
            try:
                self.pipeline.enable_vae_slicing()
            except AttributeError:
                pass
        else:
            self.pipeline.to("cpu")
            print("Warning: img2img generation on CPU may be very slow.")

    def prepare_image(self, image_path, width=512, height=512):
        """
        Load the catalog image, correct its orientation, and
        fit it into the requested canvas without distortion.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image not found: {image_path}")
        if width % 8 != 0:
            raise ValueError("Width must be divisible by 8.")
        if height % 8 != 0:
            raise ValueError("Height must be divisible by 8.")

        image = Image.open(image_path).convert("RGB")
        image = ImageOps.exif_transpose(image)

        # Resize and crop to the final size while
        # maintaining the original aspect ratio.
        image = ImageOps.fit(
            image,
            size=(width, height),
            method=Image.Resampling.LANCZOS,
            centering=(0.5, 0.5)
        )
        return image

    def generate(
        self,
        image_path,
        prompt,
        negative_prompt="",
        strength=0.40,
        guidance_scale=7.5,
        inference_steps=30,
        seed=42,
        width=512,
        height=512
    ):
        """
        Generate one variation from a catalog image.
        Lower strength: More faithful to original image.
        Higher strength: More creative reinterpretation.
        """
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength must be between 0.0 and 1.0.")

        initial_image = self.prepare_image(
            image_path=image_path,
            width=width,
            height=height
        )

        generator_device = "cuda" if self.device == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(int(seed))

        result = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=initial_image,
            strength=float(strength),
            guidance_scale=float(guidance_scale),
            num_inference_steps=int(inference_steps),
            generator=generator
        )
        return result.images[0]
