import json
import os


PROMPT_LIBRARY_PATH = (
    "data/marketing/prompt_library.json"
)


class MarketingPromptBuilder:

    def __init__(
        self,
        prompt_library_path=(
            PROMPT_LIBRARY_PATH
        )
    ):

        if not os.path.exists(
            prompt_library_path
        ):
            raise FileNotFoundError(
                "Prompt library not found: "
                f"{prompt_library_path}"
            )

        with open(
            prompt_library_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.library = json.load(file)

    def available_styles(self):

        return list(
            self.library[
                "styles"
            ].keys()
        )

    def build_prompt(
        self,
        product,
        style_name="studio",
        campaign_goal=(
            "product awareness"
        )
    ):
        """
        Build an on-brand Stable Diffusion
        prompt from product metadata.
        """

        styles = self.library[
            "styles"
        ]

        if style_name not in styles:
            raise ValueError(
                f"Unknown style: {style_name}. "
                f"Available styles: "
                f"{list(styles.keys())}"
            )

        style = styles[
            style_name
        ]

        brand = self.library[
            "brand"
        ]

        product_name = product.get(
            "name",
            "retail product"
        )

        category = product.get(
            "category",
            "product"
        )

        color = product.get(
            "color",
            "brand-appropriate color"
        )

        material = product.get(
            "material",
            "realistic material"
        )

        key_feature = product.get(
            "key_feature",
            "premium quality"
        )

        target_audience = product.get(
            "target_audience",
            "modern customers"
        )

        brand_personality = ", ".join(
            brand["personality"]
        )

        visual_style = ", ".join(
            brand["visual_style"]
        )

        prompt = f"""
Commercial marketing image for
{product_name}, a {category}.

Product details:
{color} color, made from {material},
featuring {key_feature}.

Campaign goal:
{campaign_goal} for {target_audience}.

Visual direction:
{style["setting"]},
{style["lighting"]},
{style["composition"]},
{style["mood"]}.

RetailMind brand personality:
{brand_personality}.

Image quality:
{visual_style},
photorealistic advertising photography,
accurate product geometry,
realistic shadows,
sharp focus,
high detail,
complete product visible,
no written text,
no logo.
"""

        return " ".join(
            prompt.split()
        )

    def get_negative_prompt(self):

        return self.library[
            "negative_prompt"
        ]