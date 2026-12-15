import unittest
from unittest.mock import Mock

from snooker_view_classifier.model_backend import DinoBackend


class BackendTests(unittest.TestCase):
    def test_model_and_processor_are_loaded_once(self):
        model_loader = Mock(return_value=Mock(to=Mock(return_value=Mock()), eval=Mock()))
        processor_loader = Mock(return_value=Mock())
        backend = DinoBackend(
            "/models/dinov3", model_loader=model_loader, processor_loader=processor_loader
        )
        backend.load()
        backend.load()
        self.assertEqual(model_loader.call_count, 1)
        self.assertEqual(processor_loader.call_count, 1)
