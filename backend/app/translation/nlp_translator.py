"""Lightweight Python NLP module for gloss-to-text formatting and optional adapters."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence


@dataclass
class TranslationResult:
    raw_glosses: List[str]
    translated_text: str
    applied_rules: List[str]
    adapter: str


class TranslationAdapter(ABC):
    """Modular translation adapter interface (allows optional future Bedrock adapter)."""

    @abstractmethod
    def translate(self, glosses: Sequence[str]) -> TranslationResult:
        """Convert glosses and confirmed words into readable text."""


# Limited, conservative gloss normalisation map (never invents unsupported content)
GLOSS_NORMALISATION_MAP: Dict[str, str] = {
    "I": "I",
    "ME": "I",
    "YOU": "you",
    "HE": "he",
    "SHE": "she",
    "WE": "we",
    "THEY": "they",
    "MY": "my",
    "YOUR": "your",
    "THANK-YOU": "thank you",
    "THANK_YOU": "thank you",
    "GOOD-MORNING": "good morning",
    "GOOD_MORNING": "good morning",
    "GOOD-NIGHT": "good night",
    "GOOD_NIGHT": "good night",
    "HOW-ARE-YOU": "how are you",
}

NEGATION_MARKERS = {"NOT", "NO", "NEVER", "DONT", "DON'T"}
QUESTION_MARKERS = {"WHAT", "WHERE", "WHEN", "WHO", "WHY", "HOW", "WHICH"}
SUBJECT_PRONOUNS = {"i", "you", "he", "she", "we", "they"}
BASE_VERBS = {
    "want",
    "need",
    "have",
    "like",
    "know",
    "go",
    "come",
    "see",
    "help",
    "eat",
    "drink",
    "give",
    "take",
    "understand",
    "feel",
}


class LightweightNLPTranslator(TranslationAdapter):
    """Conservative rule-based formatter preserving gloss meaning, negations, and unknown words."""

    def translate(self, glosses: Sequence[str]) -> TranslationResult:
        cleaned = [g.strip() for g in glosses if g and g.strip()]
        if not cleaned:
            return TranslationResult(
                raw_glosses=[],
                translated_text="",
                applied_rules=[],
                adapter="lightweight_rule_nlp",
            )

        applied_rules: List[str] = []
        mapped: List[str] = []

        for token in cleaned:
            upper = token.upper()
            if upper in GLOSS_NORMALISATION_MAP:
                mapped.append(GLOSS_NORMALISATION_MAP[upper])
                if upper != GLOSS_NORMALISATION_MAP[upper]:
                    applied_rules.append("vocabulary_mapping")
            elif token.isupper() and len(token) > 1:
                # Preserve acronyms/fingerspelled proper nouns cleanly in title/lower as needed
                mapped.append(token.lower())
            else:
                mapped.append(token)

        # Limited validated SOV -> SVO reorder for 3-token [Subject, Object, BaseVerb]
        if (
            len(mapped) == 3
            and mapped[0].lower() in SUBJECT_PRONOUNS
            and mapped[2].lower() in BASE_VERBS
            and mapped[1].upper() not in NEGATION_MARKERS
            and mapped[1].upper() not in QUESTION_MARKERS
        ):
            subj, obj, verb = mapped
            if subj.lower() in {"he", "she"} and not verb.endswith("s"):
                verb = f"{verb}s"
            mapped = [subj, verb, obj]
            applied_rules.append("validated_sov_to_svo_3token")

        # Handle simple [Subject, Object/Verb, NOT] negation preservation
        if len(mapped) >= 2 and mapped[-1].upper() in NEGATION_MARKERS:
            neg = mapped.pop()
            if mapped[0].lower() in SUBJECT_PRONOUNS and len(mapped) >= 2:
                mapped.insert(1, "do not" if neg.upper() == "NOT" else neg.lower())
            else:
                mapped.append(neg.lower())
            applied_rules.append("negation_marker_preserved")

        text = re.sub(r"\s+", " ", " ".join(mapped)).strip()
        if text:
            text = text[0].upper() + text[1:]
            applied_rules.append("capitalisation")

        # Preserve question marker punctuation without fabricating words
        first_upper = cleaned[0].upper()
        last_upper = cleaned[-1].upper()
        is_question = first_upper in QUESTION_MARKERS or last_upper in QUESTION_MARKERS or "?" in text
        if is_question:
            if not text.endswith("?"):
                text = f"{text}?"
            applied_rules.append("question_punctuation")
        elif not text.endswith((".", "!", "?")):
            text = f"{text}."
            applied_rules.append("sentence_punctuation")

        # Deduplicate rule names while keeping order
        unique_rules = list(dict.fromkeys(applied_rules))
        return TranslationResult(
            raw_glosses=cleaned,
            translated_text=text,
            applied_rules=unique_rules,
            adapter="lightweight_rule_nlp",
        )


class OptionalBedrockTranslator(TranslationAdapter):
    """Disabled-by-default stub for future AWS Bedrock gloss-to-text translation."""

    def __init__(self, region: str = "ap-south-1") -> None:
        self.region = region
        self.fallback = LightweightNLPTranslator()

    def translate(self, glosses: Sequence[str]) -> TranslationResult:
        # Intentionally delegates to lightweight local NLP unless explicitly wired by user
        result = self.fallback.translate(glosses)
        return result


def build_translator(enable_bedrock: bool = False, region: str = "ap-south-1") -> TranslationAdapter:
    if enable_bedrock:
        return OptionalBedrockTranslator(region=region)
    return LightweightNLPTranslator()
