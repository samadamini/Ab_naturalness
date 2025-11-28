import torch
import torch.nn.functional as F
from transformers import BertModel, BertTokenizer, BertForMaskedLM
from .base_embedder import SequenceEmbedder
from tqdm import tqdm
import numpy as np
import pandas as pd

class IgBERTEmbedder(SequenceEmbedder):
    def __init__(self, device='cpu', name="igbert", mlm_head=False, model_path=None):
        self.device = device
        self.name = name
        if model_path is None:
            self.MODEL_PATH = "Exscientia/IgBert" if self.name.lower() == "igbert" else "Exscientia/IgBert_unpaired"

        else:
            self.MODEL_PATH = model_path
            self.name = name.split("_tuned")[0] ## stripping away the tuned from the name for proper embedding computation (paired or unpaired)

        self.tokenizer = BertTokenizer.from_pretrained(self.MODEL_PATH, do_lower_case=False)

        if not mlm_head:
            self.model = BertModel.from_pretrained(self.MODEL_PATH, add_pooling_layer=False)
        else:
            self.model = BertForMaskedLM.from_pretrained(self.MODEL_PATH)

        self.model = self.model.to(self.device)
        self.model.eval()

    def compute_embeddings(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        embeddings_list = []

        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Batches"):
            # Prepare heavy and light sequences in batches
            batch_heavy = sequences_heavy[i:i + batch_size]


            if self.name.lower() != "igbert":
                # Prepare sequences by adding spaces between residues
                prepared_sequences_heavy = [' '.join(seq) for seq in batch_heavy]

                # Tokenize and embed heavy sequences
                sequence_embeddings_heavy = SequenceEmbedder.tokenize_embeddings(prepared_sequences_heavy,
                                                                                 self.tokenizer,
                                                                                 self.model,
                                                                                 self.device)

                if not single_chain:
                    batch_light = sequences_light[i:i + batch_size]
                    prepared_sequences_light = [' '.join(seq) for seq in batch_light]
                    # Tokenize and embed light sequences
                    sequence_embeddings_light = SequenceEmbedder.tokenize_embeddings(prepared_sequences_light,
                                                                                     self.tokenizer,
                                                                                     self.model,
                                                                                     self.device)
                    sequence_embeddings = torch.cat((sequence_embeddings_heavy, sequence_embeddings_light), dim=-1)
                else:
                    sequence_embeddings = sequence_embeddings_heavy

            else:
                batch_light = sequences_light[i:i + batch_size]
                # Prepare sequences as [HEAVY] [SEP] [LIGHT]
                prepared_sequences = [
                    ' '.join(seq_heavy) + ' [SEP] ' + ' '.join(seq_light)
                    for seq_heavy, seq_light in zip(batch_heavy, batch_light)
                ]

                # Tokenize and embed paired sequences
                sequence_embeddings = SequenceEmbedder.tokenize_embeddings(prepared_sequences,
                                                                                 self.tokenizer,
                                                                                 self.model,
                                                                                 self.device)

            # Collect embeddings
            embeddings_list.append(sequence_embeddings.cpu())

        # Combine all batches
        embeddings = torch.cat(embeddings_list, dim=0)
        return embeddings

    def compute_perplexity(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):

        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(self.tokenizer.special_tokens_map.values())
        mask_id = self.tokenizer.mask_token_id
        ppl_list = []
        ppl_list_hc = []

        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Batches"):
            # Prepare heavy and light sequences in batches
            batch_heavy = sequences_heavy[i:i + batch_size]


            if self.name.lower() != "igbert":

                prepared_sequences_heavy = [' '.join(seq) for seq in batch_heavy]


                tokens_heavy = SequenceEmbedder.tokenize_sequences(prepared_sequences_heavy, self.tokenizer)
                log_prob_heavy = SequenceEmbedder.ppl_batch(tokens_heavy,
                                                            self.model,
                                                            device=self.device,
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
                                                                mask_id=mask_id,
                                                                special_tokens_ids=special_tokens_ids)

                    perplexities = torch.exp(-log_prob_heavy-log_prob_light)
                    ppl_list.append(perplexities.cpu())


            else:
                batch_light = sequences_light[i:i + batch_size]
                #Prepare sequences as [HEAVY] [SEP] [LIGHT]
                prepared_sequences = [
                    ' '.join(seq_heavy) + ' [SEP] ' + ' '.join(seq_light)
                    for seq_heavy, seq_light in zip(batch_heavy, batch_light)]

                tokens = SequenceEmbedder.tokenize_sequences(prepared_sequences, self.tokenizer)
                log_prob = SequenceEmbedder.ppl_batch(tokens,
                                                      self.model,
                                                      device=self.device,
                                                      mask_id=mask_id,
                                                      special_tokens_ids=special_tokens_ids)

                perplexities = torch.exp(-log_prob)
                ppl_list.append(perplexities.cpu())



        # Combine all batches
        ppl = torch.cat(ppl_list, dim=0) if ppl_list else None
        ppl_hc = torch.cat(ppl_list_hc, dim=0) if ppl_list_hc else None
        return ppl, ppl_hc

    def compute_heatmap(self, sequence_heavy, sequence_light, single_chain=False):
        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(self.tokenizer.special_tokens_map.values())
        mask_id = self.tokenizer.mask_token_id
        AMINO_ACIDS = []
        for item in self.tokenizer.get_vocab():
            # if item[0] not in self.tokenizer.special_tokens_map.values():
            AMINO_ACIDS.append(item)

        # print(f"The amino acids list: {AMINO_ACIDS}")

        if self.name.lower() != "igbert":
            prepared_sequences = [' '.join(sequence_heavy)]
            heatmap = SequenceEmbedder.unpaired_heatmap(prepared_sequences,
                                                        self.model,
                                                        self.tokenizer,
                                                        AMINO_ACIDS,
                                                        self.device,
                                                        mask_id,
                                                        special_tokens_ids)

            if not single_chain:
                prepared_sequences = [' '.join(sequence_light)]

                heatmap_light = SequenceEmbedder.unpaired_heatmap(prepared_sequences,
                                                                  self.model,
                                                                  self.tokenizer,
                                                                  AMINO_ACIDS,
                                                                  self.device,
                                                                  mask_id,
                                                                  special_tokens_ids)
                heatmap = pd.concat([heatmap, heatmap_light], axis=0)
        else:
            # Prepare sequences as [HEAVY] [SEP] [LIGHT]
            prepared_sequences = [' '.join(sequence_heavy) + ' [SEP] ' + ' '.join(sequence_light)]
            heatmap = SequenceEmbedder.unpaired_heatmap(prepared_sequences,
                                                        self.model,
                                                        self.tokenizer,
                                                        AMINO_ACIDS,
                                                        self.device,
                                                        mask_id,
                                                        special_tokens_ids)

        return heatmap

    def compute_probability(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):


        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(self.tokenizer.special_tokens_map.values())
        ids2tokens = self.tokenizer.convert_ids_to_tokens
        mask_id = self.tokenizer.mask_token_id
        paired_batches = []
        heavy_batches = []
        light_batches = []


        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Batches"): #len(sequences_heavy)
            # Prepare heavy and light sequences in batches
            batch_heavy = sequences_heavy[i:i + batch_size]


            if self.name.lower() != "igbert":

                prepared_sequences_heavy = [' '.join(seq) for seq in batch_heavy]

                tokens_heavy = SequenceEmbedder.tokenize_sequences(prepared_sequences_heavy, self.tokenizer)
                prob_heavy = SequenceEmbedder.probability_batch(tokens_heavy,
                                                            self.model,
                                                            ids2tokens,
                                                            device=self.device,
                                                            mask_id=mask_id,
                                                            special_tokens_ids=special_tokens_ids)

                heavy_batches.append(prob_heavy)


                if not single_chain:
                    batch_light = sequences_light[i:i + batch_size]
                    prepared_sequences_light = [' '.join(seq) for seq in batch_light]
                    tokens_light = SequenceEmbedder.tokenize_sequences(prepared_sequences_light, self.tokenizer)
                    prob_light = SequenceEmbedder.probability_batch(tokens_light,
                                                                self.model,
                                                                ids2tokens,
                                                                device=self.device,
                                                                mask_id=mask_id,
                                                                special_tokens_ids=special_tokens_ids)
                    light_batches.append(prob_light)


            else:
                batch_light = sequences_light[i:i + batch_size]
                #Prepare sequences as [HEAVY] [SEP] [LIGHT]
                prepared_sequences = [
                    ' '.join(seq_heavy) + ' [SEP] ' + ' '.join(seq_light)
                    for seq_heavy, seq_light in zip(batch_heavy, batch_light)]

                tokens = SequenceEmbedder.tokenize_sequences(prepared_sequences, self.tokenizer)
                batch_output = SequenceEmbedder.probability_batch(tokens,
                                                      self.model,
                                                      ids2tokens,
                                                      device=self.device,
                                                      mask_id=mask_id,
                                                      special_tokens_ids=special_tokens_ids)

                paired_batches.append(batch_output)

        return paired_batches, heavy_batches, light_batches



