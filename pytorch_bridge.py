import os
import sys
import glob
import logging
import time
from typing import Any, Dict, List, Text

from rasa.engine.graph import GraphComponent, ExecutionContext
from rasa.engine.recipes.default_recipe import DefaultV1Recipe
from rasa.engine.storage.resource import Resource
from rasa.engine.storage.storage import ModelStorage
from rasa.shared.nlu.training_data.message import Message
from rasa.shared.nlu.training_data.training_data import TrainingData
from rasa.shared.nlu.constants import INTENT, INTENT_RANKING_KEY, ENTITIES, TEXT

logger = logging.getLogger(__name__)

DIET_DIR = r"S:\DIET-pytorch"
if DIET_DIR not in sys.path:
    sys.path.insert(0, DIET_DIR)

try:
    from DIET.inferencer import Inferencer
except ImportError as e:
    logger.error(f"Failed to import DIET inferencer: {e}")
    Inferencer = None


def find_valid_checkpoint():
    """Find the best checkpoint. Prefers char-based (small, fast) over indicbert."""
    pattern = os.path.join(DIET_DIR, "lightning_logs", "**", "*.ckpt")
    checkpoints = glob.glob(pattern, recursive=True)
    if not checkpoints:
        return None

    # Check indicbert checkpoints separately - they take ~48s to load
    # and probably won't converge well on this small dataset
    non_indicbert = [
        c for c in checkpoints
        if "diet_kannada_best.ckpt" in c
        or c.endswith("diet_kannada_best.ckpt")
    ]

    if non_indicbert:
        return non_indicbert[0]

    # Fall back to any checkpoint sorted by mtime
    checkpoints.sort(key=os.path.getmtime, reverse=True)
    return checkpoints[0]


@DefaultV1Recipe.register(
    DefaultV1Recipe.ComponentType.INTENT_CLASSIFIER,
    is_trainable=True
)
class PyTorchIntentClassifier(GraphComponent):
    def __init__(self, config: Dict[Text, Any], name: Text, storage: ModelStorage, resource: Resource) -> None:
        self.config = config
        self.name = name
        self._storage = storage
        self._resource = resource
        self.confidence_threshold = config.get("confidence_threshold", 0.3)

        self.inferencer = None
        checkpoint = find_valid_checkpoint()

        if checkpoint and Inferencer is not None:
            start = time.time()
            try:
                self.inferencer = Inferencer(checkpoint)
                elapsed = time.time() - start
                logger.info(f"PyTorch DIET loaded from {checkpoint} ({elapsed:.1f}s)")
            except Exception as e:
                logger.error(f"Failed to load checkpoint {checkpoint}: {e}")
        else:
            logger.warning("No checkpoint found. Run train_kannada.py in S:/DIET-pytorch first.")

    @classmethod
    def create(
        cls,
        config: Dict[Text, Any],
        model_storage: ModelStorage,
        resource: Resource,
        execution_context: ExecutionContext,
    ) -> "PyTorchIntentClassifier":
        return cls(config, execution_context.node_name, model_storage, resource)

    def train(self, training_data: TrainingData) -> Resource:
        logger.info("Training is handled by train_kannada.py in S:/DIET-pytorch. Skipping.")
        return self._resource

    def process(self, messages: List[Message]) -> List[Message]:
        if not self.inferencer:
            return messages

        for message in messages:
            text = message.get(TEXT)
            if not text:
                continue

            try:
                result = self.inferencer.inference(text, intent_topk=5)
            except Exception as e:
                logger.error(f"Inference failed for '{text}': {e}")
                continue

            intent = result.get("intent", {"name": None, "confidence": 0.0})
            conf = intent.get("confidence", 0.0)

            if conf >= self.confidence_threshold:
                message.set(INTENT, intent, add_to_output=True)
                message.set(INTENT_RANKING_KEY, result.get("intent_ranking", []), add_to_output=True)

            existing_entities = message.get(ENTITIES, [])
            pytorch_entities = result.get("entities", [])
            for ent in pytorch_entities:
                ent["extractor"] = "PyTorchIntentClassifier"
            message.set(ENTITIES, existing_entities + pytorch_entities, add_to_output=True)

        return messages
