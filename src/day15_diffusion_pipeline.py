import os

import torch

from dotenv import load_dotenv

from diffusers import (
    StableDiffusionPipeline,
    DPMSolverMultistepScheduler
)


load_dotenv()


DEFAULT_MODEL_ID = os.getenv(
    "DIFFUSION_MODEL_ID",
    "runwayml/stable-diffusion-v1-5"
)

HF_TOKEN = os.getenv(
    "HF_TOKEN"
)


class DiffusionImagePipeline:

    def __init__(
        self,
        model_id=DEFAULT_MODEL_ID
    ):
        """
        Load Stable Diffusion using the
        best available device.
        """

        self.model_id = model_id

        if torch.cuda.is_available():

            self.device = "cuda"

            self.dtype = torch.float16

        else:

            self.device = "cpu"

            self.dtype = torch.float32

        print(
            "Loading diffusion model:",
            self.model_id
        )

        print(
            "Execution device:",
            self.device
        )

        load_arguments = {
            "torch_dtype": self.dtype,
            "use_safetensors": True
        }

        if HF_TOKEN:
            load_arguments["token"] = HF_TOKEN

        self.pipeline = (
            StableDiffusionPipeline
            .from_pretrained(
                self.model_id,
                **load_arguments
            )
        )

        self.pipeline.scheduler = (
            DPMSolverMultistepScheduler
            .from_config(
                self.pipeline.scheduler.config
            )
        )

        if self.device == "cuda":

            self.pipeline.to(
                self.device
            )

            # Helps reduce VRAM usage.
            self.pipeline.enable_attention_slicing()

            try:
                self.pipeline.enable_vae_slicing()
            except AttributeError:
                pass

        else:

            self.pipeline.to(
                self.device
            )

            print(
                "Warning: Stable Diffusion on "
                "CPU can be very slow."
            )

    def generate(
        self,
        prompt,
        negative_prompt,
        seed=42,
        guidance_scale=7.5,
        inference_steps=30,
        width=512,
        height=512
    ):
        """
        Generate one deterministic image.

        Reusing the same seed and parameters
        should produce a reproducible result
        under the same runtime configuration.
        """

        if width % 8 != 0:
            raise ValueError(
                "Width must be divisible by 8."
            )

        if height % 8 != 0:
            raise ValueError(
                "Height must be divisible by 8."
            )

        generator_device = (
            "cuda"
            if self.device == "cuda"
            else "cpu"
        )

        generator = torch.Generator(
            device=generator_device
        ).manual_seed(
            int(seed)
        )

        result = self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=generator,
            guidance_scale=float(
                guidance_scale
            ),
            num_inference_steps=int(
                inference_steps
            ),
            width=int(width),
            height=int(height)
        )

        return result.images[0]