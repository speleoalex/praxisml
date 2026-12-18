"""PhysisML's TorchGPT (pre-LN decoder, tied LM head), cut down to what a
running model needs: answer, be trained further, be saved.

Layer names match PhysisML commit 372b8dd, so its checkpoints load as they are.
"""
import os

import torch
import torch.nn as nn

from .tokenizer import Tokenizer

# The model answers in one short sentence; a longer output is a runaway.
MAX_ANSWER_TOKENS = 40
# Before this many tokens the end of the answer is not accepted: PhysisML
# measured bare end-of-answer replies without it. The first token is the space
# that separates the answer from the request.
MIN_ANSWER_TOKENS = 4
ENDS_SENTENCE = (".", "!", "?")


class GPT(nn.Module):
    def __init__(self, vocab_size: int, active_vocab_size: int, d_model: int, n_heads: int,
                 n_layers: int, d_ff: int, max_seq_len: int, dropout: float = 0.0):
        super().__init__()
        self.config = {"vocab_size": vocab_size, "active_vocab_size": active_vocab_size,
                       "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers,
                       "d_ff": d_ff, "max_seq_len": max_seq_len}
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model, n_heads, d_ff, dropout, activation="gelu",
                batch_first=True, norm_first=True)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (B, T) -> logits (B, T, vocab_size). Slots the vocabulary does
        not use yet are masked out, as PhysisML does for its dormant tokens."""
        length = ids.shape[1]
        x = self.drop(self.tok_emb(ids) + self.pos_emb(torch.arange(length)))
        mask = torch.triu(torch.full((length, length), float("-inf")), diagonal=1)
        for block in self.blocks:
            x = block(x, src_mask=mask, is_causal=True)
        logits = self.lm_head(self.ln_f(x))
        active = self.config["active_vocab_size"]
        if active < logits.shape[-1]:
            logits = logits.clone()
            logits[..., active:] = float("-inf")
        return logits

    @torch.no_grad()
    def answer(self, tokenizer: Tokenizer, prompt: str) -> tuple[str, float]:
        """Greedy answer and its confidence: the lowest probability among the
        chosen tokens, so one uncertain token is enough to distrust the answer.

        The answer ends at the end-of-answer token or at the first token that
        closes a sentence, PhysisML's stop rule for free requests."""
        ids = tokenizer.encode(prompt)[-(self.config["max_seq_len"] - MAX_ANSWER_TOKENS):]
        if not ids:
            return "", 0.0
        output: list[int] = []
        confidence = 1.0
        undecodable = [token for token in range(self.config["active_vocab_size"])
                       if token not in tokenizer.vocab]
        for _ in range(MAX_ANSWER_TOKENS):
            logits = self(torch.tensor([ids + output]))[0, -1]
            logits[undecodable] = float("-inf")
            if len(output) < MIN_ANSWER_TOKENS:
                logits[tokenizer.eos_id] = float("-inf")
            probability, next_id = logits.softmax(-1).max(0)
            if next_id.item() == tokenizer.eos_id:
                break
            confidence = min(confidence, probability.item())
            output.append(next_id.item())
            if tokenizer.decode(output).rstrip().endswith(ENDS_SENTENCE):
                break
        return " ".join(tokenizer.decode(output).split()), confidence

    def save(self, path) -> None:
        # Written aside and swapped in: a running server never loads half a file.
        temporary = f"{path}.tmp"
        torch.save({"config": self.config, "state_dict": self.state_dict()}, temporary)
        os.replace(temporary, path)

    @classmethod
    def load(cls, path, dropout: float = 0.0) -> "GPT":
        """Answering needs no dropout; training on from a saved model does."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = dict(data["config"])
        config.setdefault("active_vocab_size", config["vocab_size"])
        model = cls(**config, dropout=dropout)
        model.load_state_dict(data["state_dict"])
        return model.eval()
