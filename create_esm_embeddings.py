import os
import pickle

import esm
import pandas as pd
import torch
from tqdm import tqdm

from configss import Configs


def create_embeddings():
    """Generate and save ESM-2 embeddings for the dataset's protein sequences."""
    config = Configs()
    # Set data_path in configss.py to the CSV file containing the Target column.
    output_path = "protein_esm_embeddings.pkl"  # Change this path to choose where the embeddings are saved.

    if os.path.exists(output_path):
        print(f"Embedding file '{output_path}' already exists. Skipping generation.")
        return

    print("Generating protein ESM-2 embeddings from a local model...")

    try:
        df = pd.read_csv(config.data_path)
    except FileNotFoundError:
        print(f"Data file not found at '{config.data_path}'. Check data_path in configss.py.")
        return

    unique_proteins = df["Target"].unique()
    print(f"Found {len(unique_proteins)} unique protein sequences.")

    model_path = "/path/to/esm2_t33_650M_UR50D.pt"  # Set this to your local ESM-2 checkpoint path.

    if not os.path.exists(model_path):
        print(f"Model file not found at '{model_path}'. Check the path and filename.")
        return

    print(f"Loading model from: {model_path}")
    model, alphabet = esm.pretrained.load_model_and_alphabet(model_path)

    batch_converter = alphabet.get_batch_converter()
    model.eval()

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"ESM-2 650M model loaded on: {device}")

    protein_embeddings = {}
    with torch.no_grad():
        for protein_seq in tqdm(unique_proteins, desc="Generating embeddings"):
            if len(protein_seq) > 1022:
                protein_seq = protein_seq[:1022]

            data = [("protein", protein_seq)]
            batch_labels, batch_strs, batch_tokens = batch_converter(data)
            batch_tokens = batch_tokens.to(device)

            # Extract and average residue representations from layer 33.
            results = model(batch_tokens, repr_layers=[33], return_contacts=False)
            embedding = (
                results["representations"][33][0, 1 : len(protein_seq) + 1]
                .mean(0)
                .cpu()
                .numpy()
            )
            protein_embeddings[protein_seq] = embedding

    with open(output_path, "wb") as f:
        pickle.dump(protein_embeddings, f)

    print(f"Embeddings saved to '{output_path}'.")
    print("Set protein_embedding_dim to 1280 in configss.py.")


if __name__ == "__main__":
    create_embeddings()
