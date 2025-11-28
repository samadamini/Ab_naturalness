from abc import ABC, abstractmethod
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

class SequenceEmbedder(ABC):
    @staticmethod
    def tokenize_sequences(sequences, tokenizer):
        tokens = tokenizer.batch_encode_plus(
            sequences,
            add_special_tokens=True,
            # pad_to_max_length=True,
            padding=True,  # replaces pad_to_max_length=True
            truncation=True,
            return_tensors="pt",
            return_special_tokens_mask=True
        )
        return tokens

    @staticmethod
    def embed_sequences(tokens, model, device=torch.device('cpu'), return_logits=False, seq2seq=False):
        with torch.no_grad():
            if seq2seq:
                output = model(
                    input_ids=tokens['input_ids'].to(device),
                    labels=tokens['input_ids'].to(device),
                    attention_mask=tokens['attention_mask'].to(device)
                )
            else:
                output = model(
                    input_ids=tokens['input_ids'].to(device),
                    attention_mask=tokens['attention_mask'].to(device)
                )
        return output.logits if return_logits else output.last_hidden_state

    @staticmethod
    def get_sequence_embeddings(tokens, residue_embeddings, device=torch.device("cpu")):
        special_tokens_mask = tokens["special_tokens_mask"].to(device)
        residue_embeddings[special_tokens_mask == 1] = 0
        sequence_embeddings_sum = residue_embeddings.sum(1)
        sequence_lengths = torch.sum(special_tokens_mask == 0, dim=1)
        sequence_embeddings = sequence_embeddings_sum / sequence_lengths.unsqueeze(1)
        return sequence_embeddings

    @staticmethod
    def tokenize_embeddings(prepared_sequences, tokenizer, model, device):
        tokens = SequenceEmbedder.tokenize_sequences(prepared_sequences, tokenizer)
        residue_embeddings = SequenceEmbedder.embed_sequences(tokens, model, device=device)
        sequence_embeddings = SequenceEmbedder.get_sequence_embeddings(tokens, residue_embeddings, device=device)
        return sequence_embeddings

    @staticmethod
    def input_ids_batch_masking(input_ids, location, mask_id=4, special_tokens_id=[]):
        assert location in range(input_ids.shape[1]), "Location must be within the length of input_ids"
        for batch in range(input_ids.shape[0]):
            if input_ids[batch, location] not in special_tokens_id:
                input_ids[batch, location] = mask_id
        return input_ids

    @staticmethod
    def heatmap_seq2aa(tokens, model, tokenizer, AMINO_ACIDS, device="cpu", mask_id=4, special_tokens_ids=[]):
        ids2tokens = tokenizer.convert_ids_to_tokens
        tokens2ids = tokenizer.convert_tokens_to_ids

        input_ids = tokens["input_ids"].to(device).squeeze(0)
        attention_mask = tokens["attention_mask"].to(device).squeeze(0)

        seq_len = input_ids.shape[0]
        amino_acid_ids = [tokens2ids(aa) for aa in AMINO_ACIDS]

        probs_matrix = {aa: [] for aa in AMINO_ACIDS}
        true_aa = []

        for location in range(seq_len):
            token_id = input_ids[location].item()
            # if token_id in special_tokens_ids:
            #     continue  # skip special tokens

            # Store the true AA for this position
            aa_char = ids2tokens(token_id)
            true_aa.append(aa_char)

            # Mask the current position
            masked_input_ids = SequenceEmbedder.input_ids_batch_masking(
                input_ids.unsqueeze(0).clone(), location, mask_id=mask_id, special_tokens_id=special_tokens_ids
            ).squeeze(0)

            tokens_masked = {
                "input_ids": masked_input_ids.unsqueeze(0),
                "attention_mask": attention_mask.unsqueeze(0)
            }

            logits_heavy = SequenceEmbedder.embed_sequences(tokens_masked, model, device=device, return_logits=True, seq2seq=True)
            logits_heavy = logits_heavy.squeeze(0)  # (seq_len, vocab_size)

            softmax_values = F.softmax(logits_heavy[location, :], dim=-1)  # (vocab_size,)

            # For each amino acid, get the probability
            for aa, tok_id in zip(AMINO_ACIDS, amino_acid_ids):
                probs_matrix[aa].append(softmax_values[tok_id].item())

        # Create DataFrame
        df = pd.DataFrame(probs_matrix).T  # Rows = AAs, Columns = positions
        df.columns = [f"pos{i}" for i in range(df.shape[1])]  # nice position names
        df = pd.concat([pd.DataFrame([true_aa], index=["input seq"], columns=df.columns), df])

        return df
    @staticmethod
    def unpaired_heatmap(prepared_sequences, model, tokenizer, amino_acids, device, mask_id, special_tokens_ids):
        tokens = SequenceEmbedder.tokenize_sequences(prepared_sequences, tokenizer)
        heatmap = SequenceEmbedder.heatmap_seq2aa(tokens,
                                                  model,
                                                  tokenizer,
                                                  amino_acids,
                                                  device=device,
                                                  mask_id=mask_id,
                                                  special_tokens_ids=special_tokens_ids)
        return heatmap

    @staticmethod
    def probability_batch(tokens, model, ids2tokens, device="cpu", mask_id=4, special_tokens_ids=[]):

        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)

        batch_len, seq_len = input_ids.shape

        # Initialize storage for probabilities
        all_probs = torch.zeros(batch_len, seq_len, device=device)

        for location in range(seq_len):

            masking_targets_id = [input_ids[t, location].item() for t in range(batch_len)]

            masked_input_ids = SequenceEmbedder.input_ids_batch_masking(
                input_ids.clone(),
                location,
                mask_id=mask_id,
                special_tokens_id=special_tokens_ids
            )

            tokens_masked = {"input_ids": masked_input_ids, "attention_mask": attention_mask}

            logits_heavy = SequenceEmbedder.embed_sequences(tokens_masked, model, device=device, return_logits=True)

            softmax_values = F.softmax(logits_heavy[:, location, :], dim=-1)

            # Extract probabilities of the target tokens
            target_ids_tensor = torch.tensor(masking_targets_id, device=device)
            prob_values = softmax_values[torch.arange(batch_len), target_ids_tensor]

            all_probs[:, location] = prob_values

        output = []
        for b in range(batch_len):
            seq_output = []
            for pos in range(seq_len):
                token_id = input_ids[b, pos].item()
                token_str = ids2tokens(token_id)
                probability = all_probs[b, pos].item()
                seq_output.append({"token": token_str, "probability": probability})
            output.append(seq_output)

        return output

    ## the function where the cdr ppl calculation is possible
    # @staticmethod
    # def ppl_batch(tokens, model, device="cpu", mask_id=4, special_tokens_ids=[], locations_ids=None):
    #     batch_len = tokens["input_ids"].shape[0]
    #     seq_len = tokens["input_ids"].shape[1]
    #
    #     # Initialize storage for log probabilities
    #     log_probs_per_sequence = torch.zeros(batch_len, device=device)
    #
    #     for location in range(seq_len):
    #         if locations_ids:
    #             ## padding the locations_ids
    #             max_len = max(len(loc) for loc in locations_ids)  # Find longest sublist
    #             padded_loc = [loc + [-1] * (max_len - len(loc)) for loc in locations_ids]
    #             mask_cdr = torch.any(location * torch.ones(batch_len).unsqueeze(1) == torch.tensor(padded_loc), dim=1)
    #             if not mask_cdr.any():
    #                 continue
    #         masking_targets_id = [tokens["input_ids"][t, location].item() for t in range(batch_len)]
    #
    #         masked_input_ids = SequenceEmbedder.input_ids_batch_masking(
    #             tokens["input_ids"].clone(),
    #             location,
    #             mask_id=mask_id,
    #             special_tokens_id=special_tokens_ids
    #         )
    #
    #         tokens_masked = {"input_ids": masked_input_ids, "attention_mask": tokens["attention_mask"]}
    #
    #         logits_heavy = SequenceEmbedder.embed_sequences(tokens_masked, model, device=device, return_logits=True)
    #
    #         softmax_values = F.softmax(logits_heavy[:, location, :], dim=-1)
    #
    #         # Extract probabilities of the target tokens
    #         selected_values = softmax_values[torch.arange(batch_len), masking_targets_id]
    #         selected_values = selected_values
    #
    #         # Avoid special tokens for perplexity calculation
    #         mask = ~torch.isin(torch.tensor(masking_targets_id), torch.tensor(special_tokens_ids))
    #
    #         # Avoid non-CDR tokens for perplexity calculation
    #         if locations_ids:
    #             mask = mask * mask_cdr
    #
    #
    #         # Accumulate exp negative log probabilities for valid tokens
    #         mask = mask.to(device)
    #         log_probs_per_sequence += torch.log(selected_values) * mask
    #
    #     # Masking the special token input_ids
    #     mask_special = ~torch.isin(tokens["input_ids"], torch.tensor(special_tokens_ids))
    #     valid_token_counts = mask_special.sum(dim=1)
    #     if locations_ids:
    #         valid_token_counts = torch.tensor([len(loc) for loc in locations_ids], dtype=torch.float)
    #     valid_token_counts = valid_token_counts.to(device)
    #     log_probabilities = log_probs_per_sequence / valid_token_counts
    #
    #     return log_probabilities

    ## The first version of calculating ppl for all of the sequences it's now updated in the new function -- just keeping this for a reference that how the ppl was calculated
    @staticmethod
    def ppl_batch(tokens, model, device="cpu", mask_id=4, special_tokens_ids=[], seq2seq=False):
    # def ppl_batch(tokens, model, tokenizer, mask_id=4, special_tokens_ids=[], seq2seq=False):

        batch_len = tokens["input_ids"].shape[0]
        seq_len = tokens["input_ids"].shape[1]

        # Initialize storage for log probabilities
        log_probs_per_sequence = torch.zeros(batch_len, device=device)

        for location in range(seq_len):
            masking_targets_id = [tokens["input_ids"][t, location].item() for t in range(batch_len)]
            # print("making target id",masking_targets_id, [tokenizer.convert_ids_to_tokens(i) for i in masking_targets_id])

            masked_input_ids = SequenceEmbedder.input_ids_batch_masking(
                tokens["input_ids"].clone(),
                location,
                mask_id=mask_id,
                special_tokens_id=special_tokens_ids
            )
            # print("masked input ids",[masked_input_ids[t, :] for t in range(batch_len)])
            # print("masked input tokens", [masked_input_ids[t, location].item() for t in range(batch_len)])
            tokens_masked = {"input_ids": masked_input_ids, "attention_mask": tokens["attention_mask"]}

            logits_heavy = SequenceEmbedder.embed_sequences(tokens_masked, model, device=device, return_logits=True, seq2seq=seq2seq)

            softmax_values = F.softmax(logits_heavy[:, location, :], dim=-1)
            # print("softmax", softmax_values)

            # Extract probabilities of the target tokens
            selected_values = softmax_values[torch.arange(batch_len), masking_targets_id]

            # Avoid special tokens for perplexity calculation
            mask = ~torch.isin(torch.tensor(masking_targets_id), torch.tensor(special_tokens_ids))

            # Accumulate exp negative log probabilities for valid tokens
            mask = mask.to(device)
            valid_probs_mask = selected_values > 0  # This ensures we only take log of valid probabilities
            safe_log_probs = torch.zeros_like(selected_values)
            safe_log_probs[valid_probs_mask] = torch.log(selected_values[valid_probs_mask])
            log_probs_per_sequence += safe_log_probs * mask

        # Masking the special token input_ids
        mask_special = ~torch.isin(tokens["input_ids"], torch.tensor(special_tokens_ids))
        valid_token_counts = mask_special.sum(dim=1)
        valid_token_counts = valid_token_counts.to(device)
        log_probabilities = log_probs_per_sequence / valid_token_counts

        return log_probabilities


    @abstractmethod
    def compute_embeddings(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        pass

    @abstractmethod
    def compute_perplexity(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        pass

    @abstractmethod
    def compute_probability(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        pass