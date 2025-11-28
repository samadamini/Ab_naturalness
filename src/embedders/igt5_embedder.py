import torch
from transformers import T5EncoderModel, T5Tokenizer, AutoModelForSeq2SeqLM, T5ForConditionalGeneration
from .base_embedder import SequenceEmbedder
from tqdm import tqdm
from itertools import chain
import pandas as pd


class IgT5Embedder(SequenceEmbedder):
    def __init__(self, device='cpu', name="igt5", mlm_head=False, model_path=None):
        self.device = device
        self.name = name.split("_tuned")[0] if model_path else name

        if model_path is None:
            MODEL_PATH = "Exscientia/IgT5" if self.name.lower() == "igt5" else "Exscientia/IgT5_unpaired"
        else:
            MODEL_PATH = model_path

        self.tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH, do_lower_case=False)
        if mlm_head:
            self.tokenizer.mask_token = "<extra_id_0>"
            self.model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH)
        else:
            self.model = T5EncoderModel.from_pretrained(MODEL_PATH)


        self.model = self.model.to(self.device)
        self.model.eval()

    def compute_embeddings(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        embeddings_list = []

        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Embedding Batches"):
            # Prepare heavy and light sequences in batches
            batch_heavy = sequences_heavy[i:i + batch_size]


            if self.name.lower() != "igt5":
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
                    ' '.join(seq_heavy) + ' </s> ' + ' '.join(seq_light)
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

    def compute_heatmap(self, sequence_heavy, sequence_light,single_chain=False):
        special_tokens = list(chain(*[v if isinstance(v, list) else [v] for v in self.tokenizer.special_tokens_map.values()]))
        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(special_tokens)
        mask_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        AMINO_ACIDS = []
        for item in self.tokenizer.get_vocab():
            # if item not in special_tokens:
            AMINO_ACIDS.append(item)

            if self.name.lower() != "igt5":
                prepared_sequences = ' '.join(sequence_heavy)
                heatmap = SequenceEmbedder.unpaired_heatmap(prepared_sequences,
                                                            self.model,
                                                            self.tokenizer,
                                                            AMINO_ACIDS,
                                                            self.device,
                                                            mask_id,
                                                            special_tokens_ids)
                if not single_chain:
                    prepared_sequences = ' '.join(sequence_light)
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
                prepared_sequences = [' '.join(sequence_heavy) + ' </s> ' + ' '.join(sequence_light)]
                heatmap = SequenceEmbedder.unpaired_heatmap(prepared_sequences,
                                                            self.model,
                                                            self.tokenizer,
                                                            AMINO_ACIDS,
                                                            self.device,
                                                            mask_id,
                                                            special_tokens_ids)

            return heatmap

    def compute_perplexity(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        special_tokens = list(chain(*[v if isinstance(v, list) else [v] for v in self.tokenizer.special_tokens_map.values()]))
        special_tokens_ids = self.tokenizer.convert_tokens_to_ids(special_tokens)
        mask_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        ppl_list = []
        ppl_list_hc = []

        for i in tqdm(range(0, len(sequences_heavy), batch_size), desc="Processing Batches"):
            # Prepare heavy and light sequences in batches
            batch_heavy = sequences_heavy[i:i + batch_size]

            if self.name.lower() != "igt5":

                prepared_sequences_heavy = [' '.join(seq) for seq in batch_heavy]

                tokens_heavy = SequenceEmbedder.tokenize_sequences(prepared_sequences_heavy, self.tokenizer)
                log_prob_heavy = SequenceEmbedder.ppl_batch(tokens_heavy,
                                                            self.model,
                                                            device=self.device,
                                                            mask_id=mask_id,
                                                            special_tokens_ids=special_tokens_ids,
                                                            seq2seq=True)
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
                                                                special_tokens_ids=special_tokens_ids,
                                                                seq2seq=True)

                    perplexities = torch.exp(-log_prob_heavy - log_prob_light)
                    ppl_list.append(perplexities.cpu())


            else:
                batch_light = sequences_light[i:i + batch_size]
                # Prepare sequences as [HEAVY] [SEP] [LIGHT]
                prepared_sequences = [
                    ' '.join(seq_heavy) + ' </s> ' + ' '.join(seq_light)
                    for seq_heavy, seq_light in zip(batch_heavy, batch_light)]

                tokens = SequenceEmbedder.tokenize_sequences(prepared_sequences, self.tokenizer)
                log_prob = SequenceEmbedder.ppl_batch(tokens,
                                                      self.model,
                                                      device=self.device,
                                                      mask_id=mask_id,
                                                      special_tokens_ids=special_tokens_ids,
                                                      seq2seq=True)

                perplexities = torch.exp(-log_prob)
                ppl_list.append(perplexities.cpu())

        # Combine all batches
        ppl = torch.cat(ppl_list, dim=0) if ppl_list else None
        ppl_hc = torch.cat(ppl_list_hc, dim=0) if ppl_list_hc else None
        return ppl, ppl_hc

    """ https://github.com/RSchmirler/ProtT5-EvoTuning/blob/main/notebook/PT5_EvoTuning.ipynb
    # Unpack logits and labels from EvalPrediction
    logits_tuple, labels = eval_pred
    # Select the first element, assuming it's the logits

    logits = logits_tuple[0]

    # Convert logits and labels to tensors
    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    # Initialize the mask to select only predictions where labels are not -100
    mask = labels_tensor != -100

    # Select only the masked elements
    masked_logits = logits_tensor[mask].view(-1, logits_tensor.shape[-1])
    masked_labels = labels_tensor[mask].view(-1)

    # Calculate the loss for masked tokens
    loss_fn = torch.nn.CrossEntropyLoss(reduction='none')
    loss = loss_fn(masked_logits, masked_labels)

    # Compute the average loss
    average_loss = loss.mean().item()

    # Perplexity is the exponential of the average cross-entropy loss
    perplexity = np.exp(average_loss)

    # Calculate accuracy (correct demasking)
    # Get the predicted tokens by finding the index of the max logit
    _, predicted_tokens = torch.max(masked_logits, dim=-1)
    # Compare predicted tokens with actual tokens and compute accuracy
    correct_predictions = (predicted_tokens == masked_labels).sum().item()
    accuracy = correct_predictions / masked_labels.size(0)

    return {"perplexity": perplexity, "accuracy": accuracy}

    """

    def compute_probability(self, sequences_heavy, sequences_light, batch_size=32, single_chain=False):
        pass
