from pathlib import Path
from typing import Callable


class DinoBackend:
    """Loads one DINOv3 model and keeps it resident across all batches."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cuda",
        model_loader: Callable | None = None,
        processor_loader: Callable | None = None,
    ):
        self.model_path = str(model_path)
        self.device = device
        self._model_loader = model_loader
        self._processor_loader = processor_loader
        self.model = None
        self.processor = None

    def load(self) -> "DinoBackend":
        if self.model is not None:
            return self
        if self._model_loader is None or self._processor_loader is None:
            from transformers import AutoImageProcessor, AutoModel

            self._model_loader = AutoModel.from_pretrained
            self._processor_loader = AutoImageProcessor.from_pretrained
        self.processor = self._processor_loader(self.model_path)
        loaded_model = self._model_loader(self.model_path)
        self.model = loaded_model.to(self.device)
        self.model.eval()
        return self

    def encode(self, image_paths: list[str | Path]):
        import numpy as np
        import torch
        from PIL import Image

        self.load()
        images = []
        for path in image_paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        amp_enabled = self.device.startswith("cuda")
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=amp_enabled
        ):
            outputs = self.model(**inputs)
        vector = getattr(outputs, "pooler_output", None)
        if vector is None:
            hidden = outputs.last_hidden_state
            if hidden.ndim == 3:
                vector = hidden[:, 0]
            elif hidden.ndim == 4:
                vector = hidden.mean(dim=(-2, -1))
            else:
                raise ValueError(f"unsupported DINOv3 output shape: {tuple(hidden.shape)}")
        return np.asarray(vector.float().cpu().numpy(), dtype=np.float32)
