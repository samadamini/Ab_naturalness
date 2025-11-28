import os
import torch
import pandas as pd
from src.utils.data_utils import get_args_plm
from src.embedders.embedder_factory import get_embedder
from src.config import Config, set_seeds
from tqdm import tqdm
import numpy as np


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
    perplexity = args.perplexity
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    df = pd.read_csv(input_csv)
    # df = df.head(2)
    sequences_heavy = df[seq1].tolist()
    sequences_light = df[seq2].tolist() if not single_chain else None

    print(f"Using model: {model_name}")
    ## Using model: {model_name} excluding the sequences from {target} dataset
    model_paths = {
        "igbert_tuned": "Biogen_plm/finetuned_igbert",
        "igt5_tuned": "Biogen_plm/finetuned_igt5",
        "esm2_tuned": "Biogen_plm/finetuned_esm2",
    }
    model_path = model_paths.get(model_name, None)

    # Compute heatmap
    if perplexity:
        ppl_file = os.path.join(output_dir, f'perplexity_{model_name}.npy')
    else:
        heatmap_file = os.path.join(output_dir, f'heatmap_{model_name}.csv')

    # Check if the file exists
    if not perplexity and os.path.exists(heatmap_file) and not force_computing:
        print(f"Heatmap file found: {heatmap_file}")
    elif  perplexity and os.path.exists(ppl_file) and not force_computing:
        print(f"Perplexity file found: {ppl_file}")
    else:
        print(f"Loading the PLM model: {model_name}\n")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        embedder = get_embedder(model_name, device=device, mlm_head=True, model_path=model_path)
        if perplexity:
            print(f"Computing the ppl using {model_name}\n")
            ppl, ppl_hc = embedder.compute_perplexity(sequences_heavy, sequences_light, batch_size=16, single_chain=single_chain)
            if model_name in ['igbert_unpaired', "igt5_unpaired", "esm2", 'ems2_tuned']:
                ppl_hc = ppl_hc.numpy()
                np.save(f"{ppl_file[:-4]}_single_chain.npy", ppl_hc)
            if ppl is not None:
                ppl = ppl.numpy()
                np.save(ppl_file, ppl)
                print("Perplexity is saved in: ", ppl_file)
        else:
            print(f"Computing the heatmap using {model_name}\n")
            heatmaps = []
            for sequence_heavy, sequence_light in tqdm(zip(sequences_heavy, sequences_light), total=len(sequences_heavy)):
                htmp = embedder.compute_heatmap(sequence_heavy, sequence_light, single_chain=single_chain)
                heatmaps.append(htmp)
                break
            heatmaps = pd.concat(heatmaps)
            heatmaps.to_csv(heatmap_file)
            print("Heatmap is saved in: ", heatmap_file)



if __name__ == '__main__':
    set_seeds()
    main()