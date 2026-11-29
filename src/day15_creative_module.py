from src.marketing_generator import (
    MarketingImageGenerator
)


class RetailMindCreative:

    def __init__(self):

        self.generator = (
            MarketingImageGenerator()
        )

    def generate(
        self,
        product,
        style="studio",
        campaign_goal=(
            "product awareness"
        ),
        seed=42
    ):

        return (
            self.generator
            .generate_product_image(
                product=product,
                style=style,
                campaign_goal=(
                    campaign_goal
                ),
                seed=seed
            )
        )


if __name__ == "__main__":

    creative = RetailMindCreative()

    product = {
        "product_id": "RM001",
        "name": "SmartFit Watch",
        "category": "smartwatch",
        "color": "midnight black",
        "material": "brushed metal",
        "key_feature": (
            "fitness and sleep tracking"
        ),
        "target_audience": (
            "active professionals"
        )
    }

    result = creative.generate(
        product=product,
        style="studio",
        campaign_goal=(
            "premium product launch"
        ),
        seed=42
    )

    print(
        "\nGenerated image:",
        result["image_path"]
    )

    print(
        "Metadata:",
        result["metadata_path"]
    )

    print(
        "Seed:",
        result["seed"]
    )