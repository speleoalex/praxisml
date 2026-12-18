"""Byte-level BPE vocabulary of a PhysisML checkpoint, read-only.

PhysisML trains the vocabulary and can grow it; here it is fixed at what the
imported weights were trained with, so only encoding and decoding are kept.
"""
import json
import re

EOS = "<|EOS|>"
_SEGMENTS = re.compile(r"\S+|\s+")
_CACHE_LIMIT = 50_000


class Tokenizer:
    def __init__(self, path):
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
        self.vocab = {int(token): bytes.fromhex(text) for token, text in data["vocab"].items()}
        # Earlier merges win: the rank is the order they were learned in.
        self.merges = {}
        for rank, (first, second, merged) in enumerate(data["merges"]):
            self.merges.setdefault((int(first), int(second)), (rank, int(merged)))
        self.specials = {name: int(token) for name, token in data.get("special_tokens", {}).items()}
        if EOS not in self.specials:
            raise ValueError("tokenizer has no end-of-answer token")
        self.eos_id = self.specials[EOS]
        self._split_specials = re.compile(
            "(" + "|".join(re.escape(name) for name in self.specials) + ")")
        self._words: dict[str, list[int]] = {}

    def _encode_word(self, word: str) -> list[int]:
        tokens = self._words.get(word)
        if tokens is None:
            tokens = list(word.encode("utf-8"))
            while len(tokens) > 1:
                found = min((self.merges[pair] for pair in zip(tokens, tokens[1:])
                             if pair in self.merges), default=None)
                if found is None:
                    break
                tokens = self._merge(tokens, found[1])
            if len(self._words) >= _CACHE_LIMIT:
                self._words.clear()
            self._words[word] = tokens
        return tokens

    def _merge(self, tokens: list[int], merged: int) -> list[int]:
        """Replace, left to right, every pair that the merge rule joins."""
        result, index = [], 0
        while index < len(tokens):
            pair = tuple(tokens[index:index + 2])
            if self.merges.get(pair, (0, None))[1] == merged:
                result.append(merged)
                index += 2
            else:
                result.append(tokens[index])
                index += 1
        return result

    def encode(self, text: str) -> list[int]:
        """Whitespace stays as raw bytes and words never merge across it."""
        ids = []
        for part in self._split_specials.split(text):
            if part in self.specials:
                ids.append(self.specials[part])
                continue
            for segment in _SEGMENTS.findall(part):
                ids.extend(segment.encode("utf-8") if segment[0] in " \t\r\n"
                           else self._encode_word(segment))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Ids without bytes are skipped: the model has more slots than the
        vocabulary has tokens."""
        text = b"".join(self.vocab.get(token, b"") for token in ids).decode("utf-8", errors="replace")
        return "".join(char for char in text if (char >= " " or char in "\t\n") and char != "�")
