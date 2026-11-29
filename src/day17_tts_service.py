import os
import re
from datetime import datetime

import numpy as np
import soundfile as sf
import torch

from transformers import pipeline


# ============================================================
# 1. SETTINGS
# ============================================================

TTS_MODEL_NAME = "facebook/mms-tts-eng"

OUTPUT_DIRECTORY = "results/voice_replies"


# ============================================================
# 2. FILE-NAME HELPER
# ============================================================

def safe_file_name(value):

    value = str(value).strip().lower()

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )

    return value.strip("_")


# ============================================================
# 3. TTS SERVICE
# ============================================================

class RetailMindTTS:

    def __init__(
        self,
        model_name=TTS_MODEL_NAME
    ):

        os.makedirs(
            OUTPUT_DIRECTORY,
            exist_ok=True
        )

        self.model_name = model_name

        self.device = (
            0
            if torch.cuda.is_available()
            else -1
        )

        print(
            "Loading TTS model:",
            self.model_name
        )

        print(
            "TTS device:",
            (
                "GPU"
                if self.device == 0
                else "CPU"
            )
        )

        self.synthesizer = pipeline(
            task="text-to-speech",
            model=self.model_name,
            device=self.device
        )

    def speak(
        self,
        text,
        file_name=None
    ):
        """
        Convert a support reply into a WAV file.
        """

        text = str(text).strip()

        if not text:
            raise ValueError(
                "Text cannot be empty."
            )

        if len(text) > 1000:
            text = text[:1000]

        output = self.synthesizer(
            text
        )

        audio = output["audio"]

        sampling_rate = int(
            output["sampling_rate"]
        )

        audio = np.asarray(
            audio
        )

        audio = np.squeeze(
            audio
        )

        if file_name is None:

            timestamp = (
                datetime.now()
                .strftime(
                    "%Y%m%d_%H%M%S"
                )
            )

            file_name = (
                f"support_reply_{timestamp}.wav"
            )

        else:

            file_name = (
                f"{safe_file_name(file_name)}.wav"
            )

        output_path = os.path.join(
            OUTPUT_DIRECTORY,
            file_name
        )

        sf.write(
            output_path,
            audio,
            sampling_rate
        )

        return {
            "text": text,
            "audio_path": output_path,
            "sampling_rate": sampling_rate,
            "model": self.model_name
        }


# ============================================================
# 4. TEST
# ============================================================

if __name__ == "__main__":

    tts = RetailMindTTS()

    result = tts.speak(
        (
            "Welcome to RetailMind support. "
            "Your order information is ready."
        ),
        file_name="welcome_message"
    )

    print(
        "\nVoice reply created:"
    )

    print(result)