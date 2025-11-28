import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.config import Config
import re
import datasets
from datasets import Dataset, DatasetDict
import argparse

def get_args_plm():
    parser = argparse.ArgumentParser(description="The plm model for embedding and prediction")
    parser.add_argument("--model", type=str,
                        choices=['igbert', 'igbert_tuned', 'igbert_unpaired', "igt5", "igt5_tuned", "igt5_unpaired",
                                 "esm2", "esm2_tuned"],
                        required=True,
                        help="Specify the model to use: 'igbert', 'igbert_tuned', 'igbert_unpaired', 'igt5', 'igt5_unpaired', 'esm2_tuned', or 'esm2'")
    parser.add_argument("--target", type=str,
                        choices=['PSR', 'HIC', 'ACSINS'],
                        default='PSR',
                        help="Specify the target for prediction: 'PSR', 'HIC', or 'ACSINS'")
    parser.add_argument("--force_computing", action="store_true", help="Enable force computing")

    parser.add_argument(
        "--seq1",
        type=str,
        default="HC Sequences - Protein Sequence",
        help="Primary sequence column. By convention, this should be the heavy chain (VH)."
    )
    parser.add_argument(
        "--seq2",
        type=str,
        default="LC Sequences - Protein Sequence",
        help="Secondary sequence column. By convention, this should be the light chain (VL). Ignored if --single_chain is set."
    )
    parser.add_argument(
        "--single_chain",
        action="store_true",
        help="If set, only --seq1 will be used."
    )
    parser.add_argument(
        "--regression",
        action="store_true",
        help="If set, prediction will be performed based on the trained regression model."
    )
    parser.add_argument(
        "--perplexity",
        action="store_true",
        help="If set, perplexity computation will be performed."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default="test.csv",
        help="Path to input CSV file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Output directory to save the results"
    )
    parser.add_argument("--chunk", type=int, default=None)
    parser.add_argument("--num_chunks", type=int, default=None)

    args = parser.parse_args()

    if args.single_chain:
        print(f"[single_chain=True] Using only seq1: '{args.seq1}'")
        if args.seq2 != "LC Sequences - Protein Sequence":
            print("Warning --> seq2 is set but will be ignored in single_chain mode.")
    else:
        print(f"paired chains --> VH: '{args.seq1}', VL: '{args.seq2}'")

    return args


class DataSplit:
    def __init__(self,
                 data_path:str, validation_path=None, test_ratio=0.1,
                 vh_col='VH', vl_col='VL',
                 val_vh_col="HC Sequences - Protein Sequence", val_vl_col="LC Sequences - Protein Sequence"):

        assert data_path.endswith('.csv'), "Data format must be .csv"
        if validation_path is not None:
            assert validation_path.endswith('.csv'), "Validation data format must be .csv"
        self.data = pd.read_csv(data_path)
        self.validation_path = validation_path
        self.test_ratio = test_ratio
        self.data_vh_col = vh_col
        self.data_vl_col = vl_col
        self.val_vh_col = val_vh_col
        self.val_vl_col = val_vl_col

    def train_test_split(self):
        self.data["VHVL"] = self.data[self.data_vh_col] + self.data[self.data_vl_col]
        if self.validation_path is not None:
            df_val = pd.read_csv(self.validation_path)
            df_val["VHVL"] = df_val[self.val_vh_col] + df_val[self.val_vl_col]
            ds = {"train": self.data[~self.data.VHVL.isin(df_val.VHVL)].reset_index(drop=True),
                  "val": self.data[self.data.VHVL.isin(df_val.VHVL)].reset_index(drop=True)}
        else:
            df = self.data.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle the data
            split_idx = int(len(df) * (1 - self.test_ratio))
            ds = {
                "train": df.iloc[:split_idx].reset_index(drop=True),
                "val": df.iloc[split_idx:].reset_index(drop=True)
            }
        return self.pd2dataset(ds)

    @staticmethod
    def pd2dataset(ds):
        ds_hf = DatasetDict({
            "train": Dataset.from_pandas(ds["train"]),
            "val": Dataset.from_pandas(ds["val"])
        })
        return ds_hf

class SequenceDataset:
    def __init__(self, tokenizer, raw_datasets, model_name):
        self.tokenizer = tokenizer
        self.model_name = model_name

        if self.model_name.lower() == "esm2":

            # Drop duplicate tokenized sequences
            raw_datasets = pd.DataFrame({"VHVL": list(set(raw_datasets["VH"] + raw_datasets["VL"]))})
            raw_datasets[["VH", "VL", "Name"]] = [0, 0, 0]
            # Convert back to HF Dataset
            raw_datasets = datasets.Dataset.from_pandas(raw_datasets)

            # Apply sequence preparation (returning a dictionary)
        raw_datasets = raw_datasets.map(
            self.prepare_sequences,
            batched=True,  # Process in batches
            num_proc=4
        )

        # Tokenize sequences
        self.dataset = raw_datasets.map(
            self.tokenize_sequences,
            batched=True,
            num_proc=4,
            remove_columns=["VH", "VL", "VHVL", "Name"],  # Remove raw columns
            desc="Running tokenizer on dataset line_by_line",
        )

    def prepare_sequences(self, batch):
        if self.model_name.lower() in ["igbert_unpaired", "igt5_unpaired"]:
            prepared_sequences = [' '.join(seq) for seq in batch["VHVL"]]

        elif self.model_name.lower() == "igbert":
            prepared_sequences = [
                ' '.join(seq_heavy) + ' [SEP] ' + ' '.join(seq_light)
                for seq_heavy, seq_light in zip(batch["VH"], batch["VL"])
            ]
        elif self.model_name.lower() == "igt5":
            prepared_sequences = [
                ' '.join(seq_heavy) + ' </s> ' + ' '.join(seq_light)
                for seq_heavy, seq_light in zip(batch["VH"], batch["VL"])
            ]
        elif self.model_name.lower() == "esm2":
            prepared_sequences = batch["VHVL"]
        else:
            raise ValueError(f"Unknown model name: {self.model_name}")

        return {"prepared_seq": prepared_sequences}  # Return a dictionary

    def tokenize_sequences(self, batch):
        """Tokenize the formatted sequence."""

        return self.tokenizer(
            batch["prepared_seq"],  # Reference prepared_seq
            add_special_tokens=True,
            padding=True,
            truncation=True,
            return_tensors="pt",
            return_special_tokens_mask=True
        )

    def get_dataset(self):
        return self.dataset



def load_data(target):
    if target == "PSR":
        data_path = Config.DATA_PATH_psr
        col = 'PSR_Score'
        col_binary = 'PSR_binary'
        threshold = Config.THRESHOLD_psr
    elif target == "HIC":
        data_path = Config.DATA_PATH_hic
        col = 'HIC.retention.time'
        col_binary = 'HIC_binary'
        threshold = Config.THRESHOLD_hic
    elif target == "ACSINS":
        data_path = Config.DATA_PATH_acsins
        col = 'Delta'
        col_binary = 'Delta_binary'
        threshold = Config.THRESHOLD_acsins
    else:
        raise ValueError("Invalid target provided! It has to be in [PSR, HIC, ACSINS")

    df = pd.read_csv(data_path)
    df = df[df[col].notna()].reset_index(drop=True)
    df[col] = df[col].clip(lower=0.0)
    if col_binary not in df.columns:
        df[col_binary] = (df[col] > threshold).astype(int)
    return df

def split_data(X, y):

    return train_test_split(X, y, test_size=Config.TEST_SIZE, random_state=Config.RANDOM_STATE)

def get_cdr_locations(heavy_seqs, light_seqs, cdr_seqs, single_chain=False):
    if heavy_seqs is None or light_seqs is None and not single_chain:
        raise ValueError("Both heavy and light sequences need to be provided")
    if len(cdr_seqs) != (len(heavy_seqs) if heavy_seqs is not None else len(light_seqs)):
        raise ValueError("Number of sequences must match number of CDR pattern sets")

    all_location_ids = []

    if single_chain:
        sequences = light_seqs if heavy_seqs is None else heavy_seqs
    else:
        sequences = []
        for heavy_seq, light_seq in zip(heavy_seqs, light_seqs):
            # to account for the [cls] and [sep] token so the location_ids are aligned later after the tokenizer
            sequences.append('#' + heavy_seq + '#' + light_seq)

    # Process each sequence with its corresponding CDR patterns
    for seq, cdr_patterns in zip(sequences, cdr_seqs):
        sequence_locations = []

        for pattern in cdr_patterns:
            match = re.search(pattern, seq)
            if match:
                start, end = match.span()
                sequence_locations.extend(range(start, end))

        # Add sorted locations for this sequence
        all_location_ids.append(sequence_locations)

    return all_location_ids


def organize_cdr_sequences(df):
    # For heavy chain sequences
    cdr_seqs_heavy = [
        [
            df[f'HC Sequences - CDR1'].iloc[i],
            df[f'HC Sequences - CDR2'].iloc[i],
            df[f'HC Sequences - CDR3'].iloc[i]
        ]
        for i in range(len(df))
    ]

    # For light chain sequences
    cdr_seqs_light = [
        [
            df[f'LC Sequences - CDR1'].iloc[i],
            df[f'LC Sequences - CDR2'].iloc[i],
            df[f'LC Sequences - CDR3'].iloc[i]
        ]
        for i in range(len(df))
    ]

    # For combined sequences (heavy + light)
    cdr_seqs_combined = [
        [
            df[f'HC Sequences - CDR1'].iloc[i],
            df[f'HC Sequences - CDR2'].iloc[i],
            df[f'HC Sequences - CDR3'].iloc[i],
            df[f'LC Sequences - CDR1'].iloc[i],
            df[f'LC Sequences - CDR2'].iloc[i],
            df[f'LC Sequences - CDR3'].iloc[i]
        ]
        for i in range(len(df))
    ]

    return cdr_seqs_heavy, cdr_seqs_light, cdr_seqs_combined

def extract_probability_matrix(batch_output):
    # return a NumPy array of shape (num_sequences, seq_len) containing the probabilities.

    num_seq = len(batch_output)
    if num_seq == 0:
        return np.array([])

    seq_len = len(batch_output[0])
    # Initialize an empty array
    prob_matrix = np.zeros((num_seq, seq_len))

    for i, sequence in enumerate(batch_output):
        for j, token_info in enumerate(sequence):
            prob_matrix[i, j] = token_info["probability"]

    return prob_matrix

