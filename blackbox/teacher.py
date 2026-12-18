import torch
from run import load_model

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


class TextTeacher:
    def __init__(self):
        self.tok, self.model = load_model(MODEL, "cuda", True)
        if self.model.config._commit_hash != REVISION:
            raise ValueError("Teacher revision differs from baseline")
        self.model.eval()
        self.tok.padding_side = "left"
        self.input_tokens = 0

    @torch.inference_mode()
    def query(self, prompts, *, sample=False):
        texts = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for prompt in prompts
        ]
        batch = self.tok(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        width = batch.input_ids.shape[1]
        if width > 256:
            raise ValueError("Prompt exceeds the original token budget")
        self.input_tokens += int(batch.attention_mask.sum())
        sampling = dict(temperature=2.0, top_k=0, top_p=1.0, repetition_penalty=1.0) if sample else {}
        ids = self.model.generate(
            **batch.to("cuda"), do_sample=sample, num_beams=1, max_new_tokens=1, **sampling,
            return_dict_in_generate=False, output_scores=False, output_logits=False,
            pad_token_id=self.tok.pad_token_id,
        )
        return self.tok.batch_decode(ids[:, width:], skip_special_tokens=False)
