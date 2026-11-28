"""Minimal LLM backends for the QA experiment.

  hf         local Hugging Face chat model via transformers (no API key)
  t5         Flan-T5 (encoder-decoder; the reader in the README) from a local folder made by
             scripts/download_flan_t5.sh,
             or google/flan-t5-large from Hugging Face; no API key, CPU is fine
  openai     OpenAI chat API (needs OPENAI_API_KEY)
  anthropic  Anthropic Messages API (needs ANTHROPIC_API_KEY)
  dummy      returns the first memory line; only for testing the pipeline
"""
from __future__ import annotations

import os

SYSTEM = ("You answer questions about a long conversation between two people, using only the "
          "memories provided. Reply with a short answer (a few words), no explanation. "
          "Use exact words from the memories when possible. If the memories do not contain "
          "the answer, give your best short guess.")


SYSTEM_PERSONAL = ("You answer questions about one person, using only the memories provided from their "
                   "past chats and records. Reply with a short answer (a few words), no explanation. "
                   "Use exact words from the memories when possible. If the memories do not contain "
                   "the answer, give your best short guess.")

TURN_HEADER = "Memories (each line is one conversation turn, with its date):"
MIXED_HEADER = ("Memories (each line is one memory with its date: a conversation turn, "
                "a [fact] about a speaker, or a [session summary]):")


INSTALL_HINT = ("the reader needs torch and transformers. On a CPU machine:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "  pip install -r requirements-qa.txt")


def reader_name(kind: str, model: str | None = None) -> str:
    """The name a Backend(kind, model) would report, without loading anything. Scripts use it to find
    their answer cache, so cached answers are re-scored without torch or a model download."""
    from pathlib import Path
    if kind == "t5":
        return model or "flan-t5-large"
    if kind == "hf":
        path = model or "Qwen/Qwen2.5-1.5B-Instruct"
        return Path(path).name if Path(path).is_dir() else path
    if kind == "openai":
        return model or "gpt-4o-mini"
    if kind == "anthropic":
        return model or os.environ.get("MEMRANK_ANTHROPIC_MODEL", "claude-haiku-4-5")
    if kind == "dummy":
        return "dummy"
    raise ValueError(kind)


class LazyBackend:
    """A Backend that is built only when the first answer is needed. If torch or transformers is
    missing at that point, the script stops with the install commands instead of a traceback."""
    def __init__(self, *args, **kwargs):
        self._args, self._kwargs, self._be = args, kwargs, None

    def __getattr__(self, name):
        if self._be is None:
            try:
                self._be = Backend(*self._args, **self._kwargs)
            except ImportError as e:
                raise SystemExit(f"{e.name or e} is missing: {INSTALL_HINT}") from None
        return getattr(self._be, name)


def build_prompt(question: str, memories: list[str], header: str = TURN_HEADER) -> str:
    """The reader prompt: a header line, one memory per line, then the question."""
    if memories:
        mem = "\n".join(f"- {m}" for m in memories)
        return f"{header}\n{mem}\n\nQuestion: {question}\nShort answer:"
    return f"Question: {question}\nShort answer:"


class Backend:
    """A reader that answers a question from retrieved memories (see the module docstring for the backends)."""
    def __init__(self, kind: str, model: str | None = None, max_new_tokens: int = 32,
                 dtype: str | None = None):
        self.kind, self.max_new_tokens = kind, max_new_tokens
        if kind == "hf":
            import torch
            from pathlib import Path
            from transformers import AutoModelForCausalLM, AutoTokenizer
            path = model or "Qwen/Qwen2.5-1.5B-Instruct"
            # a local folder (scripts/download_readers.sh) is named after the folder
            self.model_name = Path(path).name if Path(path).is_dir() else path
            self.tok = AutoTokenizer.from_pretrained(path)
            dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
                dtype or ("fp16" if dev != "cpu" else "fp32")]
            self.lm = AutoModelForCausalLM.from_pretrained(path, dtype=dt).to(dev).eval()
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            self.dev = dev
        elif kind == "t5":
            import torch
            import sentencepiece as spm
            from transformers import T5ForConditionalGeneration
            from pathlib import Path
            local = Path(__file__).resolve().parent.parent / "data" / "models" / "flan-t5-large"
            path = model or (str(local) if (local / "config.json").exists() else "google/flan-t5-large")
            self.model_name = "flan-t5-large" if path == str(local) else path
            if Path(path, "spiece.model").exists():
                self.sp = spm.SentencePieceProcessor(model_file=str(Path(path, "spiece.model")))
            else:
                from transformers import AutoTokenizer
                self.sp = None
                self.tok = AutoTokenizer.from_pretrained(path)
            self.lm = T5ForConditionalGeneration.from_pretrained(path).eval()
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        elif kind == "openai":
            from openai import OpenAI
            self.client, self.model_name = OpenAI(), model or "gpt-4o-mini"
        elif kind == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic()
            self.model_name = model or os.environ.get("MEMRANK_ANTHROPIC_MODEL", "claude-haiku-4-5")
        elif kind == "dummy":
            self.model_name = "dummy"
        else:
            raise ValueError(kind)

    def answer_batch(self, items: list[tuple[str, list[str]]], header: str = TURN_HEADER) -> list[str]:
        """Answer several (question, memories) pairs. Sequential on purpose: on a 4-core CPU,
        padded batches were slower for Flan-T5 (1.5 s vs. 1.2 s per answer), with identical answers."""
        return [self.answer(q, m, header) for q, m in items]

    def answer(self, question: str, memories: list[str], header: str = TURN_HEADER,
               system: str = SYSTEM) -> str:
        """Generate a short answer to `question` from the given memory lines."""
        prompt = build_prompt(question, memories, header)
        if self.kind == "hf":
            import torch
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            # date_string pins the date that Llama 3 chat templates write into the system header,
            # so prompts (and answers) do not change from day to day; other templates ignore it
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True, date_string="26 Jul 2024")["input_ids"].to(self.dev)
            with torch.no_grad():
                out = self.lm.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                       do_sample=False, pad_token_id=self.tok.eos_token_id)
            return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        if self.kind == "t5":
            import torch
            text = system + "\n\n" + prompt
            if self.sp is not None:
                ids = torch.tensor([self.sp.encode(text)[:1023] + [1]])
            else:
                ids = self.tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids
            with torch.no_grad():
                out = self.lm.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            toks = [i for i in out[0].tolist() if i > 1]
            return (self.sp.decode(toks) if self.sp is not None
                    else self.tok.decode(toks, skip_special_tokens=True)).strip()
        if self.kind == "openai":
            r = self.client.chat.completions.create(
                model=self.model_name, temperature=0, max_tokens=self.max_new_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
            return r.choices[0].message.content.strip()
        if self.kind == "anthropic":
            r = self.client.messages.create(
                model=self.model_name, max_tokens=self.max_new_tokens, temperature=0,
                system=system, messages=[{"role": "user", "content": prompt}])
            return r.content[0].text.strip()
        return memories[0].split(": ", 1)[-1] if memories else ""
