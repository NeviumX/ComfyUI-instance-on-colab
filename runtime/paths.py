"""Where the runtime keeps things on the Colab machine.

Other modules read these as paths.NAME: the app action and the tests point them elsewhere."""

from pathlib import Path


BASE = Path("/content/comfy-session")  # The application user's tree: ComfyUI, its environment and models.
PRIVATE = Path("/content/.comfy-private")  # Root only: Drive, keys, logs and the session settings.
DRIVE_MOUNT = PRIVATE / "drive"
CONFIG = PRIVATE / "session.json"
DRIVE_MODELS = Path("/content/comfy-drive-models")  # The read-only view of Drive's models folder.
# Root's, readable by the application user: the copy of the model ledger ComfyUI reads, and the
# socket ComfyUI asks the model helper through.
SHARED = Path("/content/.comfy-shared")
LEDGER_NAME = "model-sources.json"  # In the Drive folder, beside models and environment.
MODEL_FOLDERS = ("checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "clip_vision", "vae",
                 "loras", "controlnet", "upscale_models", "embeddings", "audio_encoders", "model_patches")
# Folders in Drive's models that are not kinds of model. ComfyUI loads node code from custom_nodes and
# reads base_path and is_default in models.yaml as settings, so none of them is listed there or saved to.
NOT_MODEL_FOLDERS = frozenset({"configs", "custom_nodes", "base_path", "is_default"})
