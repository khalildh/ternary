"""Regression for the extra-space mismatch observed in actual model evaluation."""
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from scripts.stage1_language_retention import PROMPTS, generation_prompts


def test_generation_uses_exact_chat_template_without_inserting_whitespace(tmp_path):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.train_from_iterator(PROMPTS, trainers.BpeTrainer(vocab_size=1000, special_tokens=[
        "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<unk>"]))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    prompts = generation_prompts(path)
    for prompt in prompts:
        expected = [0] + tokenizer.encode("<|user|>" + prompt["prompt"] + "<|end|><|assistant|>").ids
        assert prompt["prefix"] == expected
        inserted_space = [0, 2] + tokenizer.encode(" " + prompt["prompt"]).ids + [4, 3]
        assert prompt["prefix"] != inserted_space
