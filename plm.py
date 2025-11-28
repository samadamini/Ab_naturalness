import os
import torch
import numpy as np
import pandas as pd

from src.utils.data_utils import get_args_plm
from src.embedders.embedder_factory import get_embedder
from src.utils.regression_performance import evaluate_and_plot_regression
from sklearn.metrics import r2_score, classification_report

from src.config import Config, set_seeds
import joblib


def main():
    args = get_args_plm()
    model_name = args.model
    target = args.target
    force_computing = args.force_computing
    single_chain = args.single_chain
    seq1 = args.seq1
    seq2 = args.seq2
    input_csv = args.input_csv
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    regression = args.regression

    # Load data
    df = pd.read_csv(input_csv)
    subset = [seq1, seq2]
    if single_chain:
        subset = [seq1]
    if df[subset].isnull().any().any():
        missing_counts = df[subset].isnull().sum()
        raise ValueError(f"NaN values found in {subset} columns:\n{missing_counts}")
    sequences_heavy = df[seq1].tolist()
    sequences_light = df[seq2].tolist() if not single_chain else None

    if args.num_chunks and args.num_chunks > 1:
        # count the number
        with open(input_csv, "r") as f:
            row_count = sum(1 for line in f) - 1
        chunk_size = row_count // args.num_chunks
        start = args.chunk * chunk_size
        end = (args.chunk + 1) * chunk_size if args.chunk < args.num_chunks - 1 else row_count
        df = pd.read_csv(input_csv, skiprows=range(1, start), nrows=end - start + 1)
        print(f"starting index: {start}, ending index: {end - 1}")
        sequences_heavy = df[seq1].tolist()
        sequences_light = df[seq2].tolist() if not single_chain else None


    print(f"Using model: {model_name}")
    model_paths = {
        "igbert_tuned": "Biogen_plm/finetuned_igbert",
        "igt5_tuned": "Biogen_plm/finetuned_igt5/checkpoint-11010",
        "esm2_tuned": "Biogen_plm/finetuned_esm2",
    }
    model_path = model_paths.get(model_name, None)

    file_name_extension = '_'.join([model_name, "chunk", args.chunk]) if args.chunk else model_name
    # Compute embeddings path
    embedding_file = os.path.join(output_dir, f'embeddings_{file_name_extension}.npy')


    # Check if the embedding file exists
    if os.path.exists(embedding_file) and not force_computing:
        print(f"Embedding file found: {embedding_file}")
        embeddings = np.load(embedding_file)
    else:
        # Get the embedder
        print(f"Embedding file not found or force_computing=True. Computing embeddings...")
        print(f"Loading the PLM: {model_name}\n")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        embedder = get_embedder(model_name, device=device, mlm_head=False, model_path=model_path)
        print(f"Computing the embedding using {model_name}\n")
        embeddings = embedder.compute_embeddings(sequences_heavy, sequences_light, batch_size=32, single_chain=single_chain)
        embeddings = embeddings.numpy()
        np.save(embedding_file, embeddings)

    print("Embedding shape is: ", embeddings.shape)

    if regression:
        # Regression Task
        print("Starting Regression Task...")

        X_reg = embeddings
        col = Config.target_dict[target]


    # Evaluate on the embeddings given the saved model
        best_pipeline = joblib.load(f'models_{target}/best_model_{model_name}.joblib')
        y_pred = best_pipeline.predict(X_reg)
        if target == 'PSR':
            y_pred = np.clip(y_pred, 0, 1)
        if target == 'ACSINS':
            y_pred = np.clip(y_pred, 0, None)

        if col in df.columns:
            y_reg = df[col].values.astype(float)
            report = evaluate_and_plot_regression(best_pipeline, y_reg, y_pred,
                                                  output_dir=f"{output_dir}/{model_name}",
                                                  fig_plot=False,
                                                  target=target)
            print(f"Report: {report}")
            test_r2 = r2_score(y_reg, y_pred)
            print(f'Test R2_score: {test_r2}')
        # End of Evaluate on the test set given the saved model
        df[f'prediction_{target}_{model_name}'] = y_pred
        df.to_csv(f'{output_dir}/results_{target}_{file_name_extension}.csv', index=False)
        print(f'Saved the predicitons in {output_dir}/results_{target}_{file_name_extension}.csv')


if __name__ == '__main__':
    set_seeds()
    main()
