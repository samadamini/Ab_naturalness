import torch
import esm
# from transformers import EsmModel, EsmConfig, AutoTokenizer, EsmForMaskedLM
from transformers import  AutoTokenizer, EsmForMaskedLM, AutoModel
from .base_embedder import SequenceEmbedder
from tqdm import tqdm
import torch.nn.functional as F
import re
import pandas as pd
from torch.serialization import add_safe_globals
from argparse import Namespace


class ESM2Embedder(SequenceEmbedder):
    def __init__(self, device='cpu', name="esm2",  mlm_head=False, model_path=None):
        self.device = device
        self.name = name.split("_tuned")[0] if model_path else name
        self.mlm_head = mlm_head
        self.tuned = True if model_path else False

        if model_path is None and not mlm_head:
            self.MODEL_PATH = "/home/samini/.cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt"
            add_safe_globals([Namespace])
            self.model, self.alphabet = esm.pretrained.load_model_and_alphabet_local(self.MODEL_PATH)
            self.batch_converter = self.alphabet.get_batch_converter()
        else:
            self.MODEL_PATH = model_path if model_path else "facebook/esm2_t33_650M_UR50D"
            self.model = EsmForMaskedLM.from_pretrained(self.MODEL_PATH) if mlm_head else AutoModel.from_pretrained(self.MODEL_PATH)
            self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_PATH)  # esm2_t6_8M_UR50D"

        self.model = self.model.to(self.device)
        self.model.eval()



    def clean_sequence(self, seq):
        return re.sub(r'[#?]', '-', seq)

    def prepare_sequences(self, sequences):
        data = [('seq{}'.format(i), self.clean_sequence(seq)) for i, seq in enumerate(sequences)]
        return data

    def get_embeddings(self, sequences):

        data = self.prepare_sequences(sequences)
        labels, strs, tokens = self.batch_converter(data)
        batch_lens = (tokens != self.alphabet.padding_idx).sum(1)

        with torch.no_grad():
            results = self.model(tokens.to(self.device), repr_layers=[33], return_contacts=True)
        token_embeddings = results["representations"][33]

        # Average the token embeddings (excluding special tokens)
        sequence_embeddings = []
        for idx, seq_len in enumerate(batch_lens):
            seq_emb = token_embeddings[idx, 1:seq_len-1].mean(0)
            sequence_embeddings.append(seq_emb.cpu())

        # print(f"sequence_embeddings shape in get_embedding fcn:{torch.stack(sequence_embeddings).shape}")
        return torch.stack(sequence_embeddings)


    def compute_embeddings(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        embeddings_list = []
        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Embedding Batches"):
            # Process heavy sequences
            batch_sequences_heavy = sequences_heavy[i:i + batch_size]

            if self.mlm_head or self.tuned:
                sequence_embeddings_heavy = SequenceEmbedder.tokenize_embeddings(batch_sequences_heavy,
                                                                                 self.tokenizer,
                                                                                 self.model,
                                                                                 self.device)
                if not single_chain:
                    batch_sequences_light = sequences_light[i:i + batch_size]
                    sequence_embeddings_light = SequenceEmbedder.tokenize_embeddings(batch_sequences_light,
                                                                                     self.tokenizer,
                                                                                     self.model,
                                                                                     self.device)
            else:
                sequence_embeddings_heavy = self.get_embeddings(batch_sequences_heavy)
                if not single_chain:
                    batch_sequences_light = sequences_light[i:i + batch_size]
                    sequence_embeddings_light = self.get_embeddings(batch_sequences_light)


            # Concatenate heavy and light embeddings
            if not single_chain:
                concatenated_embedding = torch.cat((sequence_embeddings_heavy, sequence_embeddings_light), dim=-1).cpu()
            else:
                concatenated_embedding = sequence_embeddings_heavy.cpu()

            embeddings_list.append(concatenated_embedding)

        # Stack embeddings into a tensor
        embeddings = torch.cat(embeddings_list, dim=0)
        print("final embedding", embeddings.shape)
        return embeddings

    def compute_perplexity(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):

        # Including ".", "-", "<null_1>" too  [29, 30, 31]
        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(self.tokenizer.special_tokens_map.values()) + [29, 30, 31]
        mask_id = self.tokenizer.mask_token_id
        ppl_list = []
        ppl_list_hc = []

        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Batches"):
            # Prepare heavy and light sequences in batches
            batch_heavy = sequences_heavy[i:i + batch_size]
            prepared_sequences_heavy = [' '.join(seq) for seq in batch_heavy]
            tokens_heavy = SequenceEmbedder.tokenize_sequences(prepared_sequences_heavy, self.tokenizer)
            log_prob_heavy = SequenceEmbedder.ppl_batch(tokens_heavy,
                                                        self.model,
                                                        device=self.device,
                                                        # tokenizer=self.tokenizer,
                                                        mask_id=mask_id,
                                                        special_tokens_ids=special_tokens_ids)

            perplexities_hc = torch.exp(-log_prob_heavy)
            ppl_list_hc.append(perplexities_hc.cpu())

            if not single_chain:
                batch_light = sequences_light[i:i + batch_size]
                prepared_sequences_light = [' '.join(seq) for seq in batch_light]
                tokens_light = SequenceEmbedder.tokenize_sequences(prepared_sequences_light, self.tokenizer)
                log_prob_light = SequenceEmbedder.ppl_batch(tokens_light,
                                                            self.model,
                                                            device=self.device,
                                                            # tokenizer=self.tokenizer,
                                                            mask_id=mask_id,
                                                            special_tokens_ids=special_tokens_ids)

                perplexities = torch.exp(-log_prob_heavy - log_prob_light)
                ppl_list.append(perplexities.cpu())

        # Combine all batches
        ppl = torch.cat(ppl_list, dim=0) if not single_chain else None
        ppl_hc = torch.cat(ppl_list_hc, dim=0)
        return ppl, ppl_hc

    def compute_heatmap(self, sequence_heavy, sequence_light, single_chain=False):
        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(self.tokenizer.special_tokens_map.values())
        mask_id = self.tokenizer.mask_token_id
        AMINO_ACIDS = []
        for item in self.tokenizer.get_vocab():
            # if item[0] not in self.tokenizer.special_tokens_map.values():
            AMINO_ACIDS.append(item)

        heatmap = SequenceEmbedder.unpaired_heatmap(sequence_heavy,
                                                    self.model,
                                                    self.tokenizer,
                                                    AMINO_ACIDS,
                                                    self.device,
                                                    mask_id,
                                                    special_tokens_ids)

        if not single_chain:
            heatmap_light = SequenceEmbedder.unpaired_heatmap(sequence_light,
                                                              self.model,
                                                              self.tokenizer,
                                                              AMINO_ACIDS,
                                                              self.device,
                                                              mask_id,
                                                              special_tokens_ids)
            heatmap = pd.concat([heatmap, heatmap_light], axis=0)

        return heatmap

    def compute_probability(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        pass