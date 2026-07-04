"""
Custom Rasa NLU Component: IndicNLP Normalizer for Kannada
Normalizes Kannada Unicode text before tokenization to fix:
- Broken virama/halant ordering
- Nukta normalization  
- Redundant anusvara/visarga
- Script-specific canonical forms
"""
import logging
from typing import Any, Dict, List, Optional, Text, Type

from rasa.engine.graph import ExecutionContext, GraphComponent
from rasa.engine.recipes.default_recipe import DefaultV1Recipe
from rasa.engine.storage.resource import Resource
from rasa.engine.storage.storage import ModelStorage
from rasa.shared.nlu.constants import TEXT
from rasa.shared.nlu.training_data.message import Message
from rasa.shared.nlu.training_data.training_data import TrainingData

logger = logging.getLogger(__name__)

# IndicNLP library imports
try:
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
    from indicnlp import common as indicnlp_common
    INDICNLP_AVAILABLE = True
except ImportError:
    INDICNLP_AVAILABLE = False
    logger.warning(
        "indic-nlp-library is not installed. "
        "IndicNLPNormalizer will pass text through without normalization. "
        "Install with: pip install indic-nlp-library"
    )


@DefaultV1Recipe.register(
    DefaultV1Recipe.ComponentType.MESSAGE_TOKENIZER,
    is_trainable=False,
)
class IndicNLPNormalizer(GraphComponent):
    """Normalizes Kannada text using the IndicNLP library.
    
    This component runs BEFORE the tokenizer in the Rasa NLU pipeline.
    It fixes common Unicode issues in Kannada input, such as:
    - Broken virama/halant characters (e.g., ನನನ → ನನ್ನ)
    - Incorrect vowel sign ordering
    - Nukta normalization for borrowed sounds
    """

    LANGUAGE = "kn"

    @classmethod
    def required_components(cls) -> List[Type]:
        return []

    @staticmethod
    def get_default_config() -> Dict[Text, Any]:
        return {
            "language": "kn",
            "remove_nuktas": False,
        }

    def __init__(
        self,
        config: Dict[Text, Any],
        name: Text,
        model_storage: ModelStorage,
        resource: Resource,
    ) -> None:
        self._config = config
        self._name = name
        self._model_storage = model_storage
        self._resource = resource
        self._language = config.get("language", "kn")

        if INDICNLP_AVAILABLE:
            self._normalizer = IndicNormalizerFactory().get_normalizer(self._language)
            logger.info(
                f"IndicNLPNormalizer initialized for language: {self._language}"
            )
        else:
            self._normalizer = None

    @classmethod
    def create(
        cls,
        config: Dict[Text, Any],
        model_storage: ModelStorage,
        resource: Resource,
        execution_context: ExecutionContext,
    ) -> "IndicNLPNormalizer":
        return cls(config, execution_context.node_name, model_storage, resource)

    @classmethod
    def load(
        cls,
        config: Dict[Text, Any],
        model_storage: ModelStorage,
        resource: Resource,
        execution_context: ExecutionContext,
        **kwargs: Any,
    ) -> "IndicNLPNormalizer":
        return cls(config, execution_context.node_name, model_storage, resource)

    def _normalize_text(self, text: Optional[Text]) -> Optional[Text]:
        """Apply IndicNLP normalization to a text string."""
        if not text or not self._normalizer:
            return text

        try:
            normalized = self._normalizer.normalize(text)
            if normalized != text:
                logger.debug(
                    f"IndicNLP normalized: '{text}' → '{normalized}'"
                )
            return normalized
        except Exception as e:
            logger.warning(f"IndicNLP normalization failed: {e}. Returning original text.")
            return text

    def train(self, training_data: TrainingData) -> Resource:
        """Normalize all training examples during training."""
        for example in training_data.training_examples:
            original_text = example.get(TEXT)
            if original_text:
                example.set(TEXT, self._normalize_text(original_text))

        logger.info(
            f"IndicNLPNormalizer: Normalized {len(training_data.training_examples)} "
            f"training examples for language '{self._language}'."
        )
        return self._resource

    def process_training_data(self, training_data: TrainingData) -> TrainingData:
        """Normalize training data (called during pipeline training)."""
        for example in training_data.training_examples:
            original_text = example.get(TEXT)
            if original_text:
                example.set(TEXT, self._normalize_text(original_text))
        return training_data

    def process(self, messages: List[Message]) -> List[Message]:
        """Normalize incoming messages during inference."""
        for message in messages:
            original_text = message.get(TEXT)
            if original_text:
                message.set(TEXT, self._normalize_text(original_text))
        return messages
