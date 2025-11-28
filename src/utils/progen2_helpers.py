from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import Dataset
from torch import nn

class Progen2Helpers:
    def __init__(self, MODEL_PATH=None,  device='cpu'):
        if MODEL_PATH is None:
            self.MODEL_PATH = "hugohrban/progen2-oas"
        else:
            self.MODEL_PATH = MODEL_PATH

        special_tokens = {"additional_special_tokens": ["[PAIR]", "[SEP]"]}
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH, trust_remote_code=True)
        self.tokenizer.pad_token = "<|pad|>"
        self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_PATH, trust_remote_code=True)

        self.tokenizer.add_special_tokens(special_tokens)

        self._resize_embeddings()
        # self.model.to(device)

    def _resize_embeddings(self):
        old_vocab_size = self.model.transformer.wte.num_embeddings
        new_vocab_size = len(self.tokenizer)
        embedding_dim = self.model.transformer.wte.embedding_dim

        # Resize input embeddings
        old_embed = self.model.transformer.wte
        new_embed = nn.Embedding(new_vocab_size, embedding_dim)
        new_embed.weight.data[:old_vocab_size] = old_embed.weight.data
        self.model.transformer.wte = new_embed

        # Resize output head
        old_lm_head = self.model.lm_head
        new_lm_head = nn.Linear(embedding_dim, new_vocab_size, bias=True)
        new_lm_head.weight.data[:old_vocab_size] = old_lm_head.weight.data
        self.model.lm_head = new_lm_head

        self.model.config.vocab_size_emb = new_vocab_size
        self.model.config.vocab_size_lm_head = new_vocab_size

        print(f"Resized embeddings to vocab size {new_vocab_size}")

    @staticmethod
    def prepare_paired_seq(hc_seqs, lc_seqs):
        assert len(hc_seqs) == len(lc_seqs), "Mismatched sequence lengths!"
        paired = []
        for hc, lc in zip(hc_seqs, lc_seqs):
            seq = f"[PAIR]1{hc}[SEP]{lc}2"
            paired.append(seq)
        return paired

class CausalModel_Dataset(Dataset):
    def __init__(self, sequences, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.samples = sequences
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.samples[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        input_ids = enc["input_ids"].squeeze()
        attention_mask = enc["attention_mask"].squeeze()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids  # for causal LM
        }
