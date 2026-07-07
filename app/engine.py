import logging
import threading

import torch

from app.config import Settings

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Loads the (optionally LoRA-adapted) Llama 3 model and runs chat generation.

    Heavy imports (transformers/peft) happen inside ``load`` so the API module
    stays importable in lightweight environments such as unit tests.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = None
        self.tokenizer = None
        self._lock = threading.Lock()  # generation is not thread-safe on one model

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    @property
    def device(self) -> str:
        if self.model is None:
            return "unloaded"
        return str(next(self.model.parameters()).device)

    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        s = self.settings
        token = s.hf_token or None
        logger.info("Loading tokenizer for %s", s.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(s.model_id, token=token)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quantization_config = None
        dtype = torch.float32
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if s.load_in_4bit:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )

        logger.info("Loading model %s (4-bit=%s)", s.model_id, quantization_config is not None)
        model = AutoModelForCausalLM.from_pretrained(
            s.model_id,
            quantization_config=quantization_config,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            token=token,
        )

        if s.adapter_path:
            from peft import PeftModel

            logger.info("Applying LoRA adapter from %s", s.adapter_path)
            model = PeftModel.from_pretrained(model, s.adapter_path, token=token)

        model.eval()
        self.model = model
        logger.info("Model ready on %s", self.device)

    @torch.no_grad()
    def chat(
        self,
        messages: list[dict],
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> tuple[str, dict[str, int]]:
        """Generate an assistant reply for a list of chat messages."""
        if not self.is_ready:
            raise RuntimeError("Model is not loaded yet")

        s = self.settings
        if not any(m["role"] == "system" for m in messages):
            messages = [{"role": "system", "content": s.system_prompt}, *messages]

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        temperature = s.temperature if temperature is None else temperature
        do_sample = temperature > 0

        with self._lock:
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or s.max_new_tokens,
                temperature=temperature if do_sample else None,
                top_p=(top_p or s.top_p) if do_sample else None,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        prompt_tokens = inputs["input_ids"].shape[1]
        new_tokens = output[0, prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": int(new_tokens.shape[0]),
            "total_tokens": prompt_tokens + int(new_tokens.shape[0]),
        }
        return text, usage
