import json
import os
import re
from datetime import datetime

import torch

from dotenv import load_dotenv

from PIL import Image, ImageOps

from diffusers import (
    StableVideoDiffusionPipeline
)

from diffusers.utils import (
    export_to_video
)


# ============================================================
# 1. SETTINGS
# ============================================================

load_dotenv()


VIDEO_MODEL_ID = os.getenv(
    "VIDEO_MODEL_ID",

    (
        "stabilityai/"
        "stable-video-diffusion-"
        "img2vid-xt"
    )
)


HF_TOKEN = os.getenv(
    "HF_TOKEN"
)


OUTPUT_DIRECTORY = (
    "results/promo_videos"
)


def safe_file_name(value):

    value = str(
        value
    ).strip().lower()


    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )


    return value.strip("_")


# ============================================================
# 2. PROMO VIDEO GENERATOR
# ============================================================

class PromoVideoGenerator:

    def __init__(
        self,
        model_id=VIDEO_MODEL_ID
    ):

        if not torch.cuda.is_available():

            raise RuntimeError(
                "Stable Video Diffusion is "
                "very memory-intensive and this "
                "implementation requires a "
                "CUDA-capable GPU."
            )


        os.makedirs(
            OUTPUT_DIRECTORY,
            exist_ok=True
        )


        self.model_id = model_id


        load_arguments = {
            "torch_dtype": (
                torch.float16
            ),

            "variant": "fp16",

            "use_safetensors": True
        }


        if HF_TOKEN:

            load_arguments["token"] = (
                HF_TOKEN
            )


        print(
            "Loading video model:",
            self.model_id
        )


        self.pipeline = (
            StableVideoDiffusionPipeline
            .from_pretrained(
                self.model_id,
                **load_arguments
            )
        )


        # Offload components when not required.
        self.pipeline.enable_model_cpu_offload()


        # Reduce memory usage in the UNet.
        self.pipeline.unet.enable_forward_chunking()


        try:

            self.pipeline.vae.enable_slicing()

            self.pipeline.vae.enable_tiling()

        except AttributeError:

            pass


    def prepare_image(
        self,
        image_path
    ):
        """
        SVD commonly uses 1024 x 576 input.
        """

        if not os.path.exists(
            image_path
        ):

            raise FileNotFoundError(
                f"Image not found: "
                f"{image_path}"
            )


        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )


        image = ImageOps.exif_transpose(
            image
        )


        # Add a neutral background while fitting
        # the product into a 16:9 video frame.
        canvas = Image.new(
            "RGB",

            (
                1024,
                576
            ),

            color=(
                245,
                245,
                245
            )
        )


        image.thumbnail(
            (
                900,
                520
            ),

            Image.Resampling.LANCZOS
        )


        x_position = (
            1024 - image.width
        ) // 2


        y_position = (
            576 - image.height
        ) // 2


        canvas.paste(
            image,

            (
                x_position,
                y_position
            )
        )


        return canvas


    def generate_video(
        self,
        image_path,
        product_id="product",
        seed=42,
        frames_per_second=7,
        motion_bucket_id=80,
        noise_aug_strength=0.02,
        decode_chunk_size=4
    ):
        """
        Turn one product image into a short
        promotional video.

        motion_bucket_id controls the amount of
        apparent motion.

        noise_aug_strength controls how much noise
        is added to the conditioning image.
        """

        conditioning_image = (
            self.prepare_image(
                image_path
            )
        )


        generator = torch.Generator(
            device="cuda"
        ).manual_seed(
            int(seed)
        )


        result = self.pipeline(
            image=conditioning_image,

            num_frames=25,

            decode_chunk_size=int(
                decode_chunk_size
            ),

            generator=generator,

            motion_bucket_id=int(
                motion_bucket_id
            ),

            noise_aug_strength=float(
                noise_aug_strength
            )
        )


        frames = result.frames[0]


        file_stem = (
            f"{safe_file_name(product_id)}_"
            f"promo_seed_{seed}_"
            f"motion_{motion_bucket_id}"
        )


        video_path = os.path.join(
            OUTPUT_DIRECTORY,

            f"{file_stem}.mp4"
        )


        metadata_path = os.path.join(
            OUTPUT_DIRECTORY,

            f"{file_stem}.json"
        )


        export_to_video(
            frames,

            video_path,

            fps=int(
                frames_per_second
            )
        )


        metadata = {
            "product_id": product_id,

            "source_image": image_path,

            "video_model_id": (
                self.model_id
            ),

            "seed": int(seed),

            "number_of_frames": (
                len(frames)
            ),

            "frames_per_second": int(
                frames_per_second
            ),

            "motion_bucket_id": int(
                motion_bucket_id
            ),

            "noise_aug_strength": float(
                noise_aug_strength
            ),

            "decode_chunk_size": int(
                decode_chunk_size
            ),

            "generated_at": (
                datetime.now()
                .isoformat()
            ),

            "video_path": video_path
        }


        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )


        return {
            "video_path": video_path,

            "metadata_path": (
                metadata_path
            ),

            "frame_count": len(
                frames
            ),

            "fps": frames_per_second,

            "seed": seed
        }