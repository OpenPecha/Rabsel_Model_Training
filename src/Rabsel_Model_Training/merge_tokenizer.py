import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def merge_tokenizer_and_model(
    base_model_path: str,
    custom_tokenizer_path: str,
    output_path: str
):
    """
    Merges a custom tokenizer with a base model and its tokenizer.

    Args:
        base_model_path (str): Path or Hugging Face ID of the base model (e.g., "google/gemma-3-9b").
        custom_tokenizer_path (str): Path or Hugging Face ID of the custom tokenizer.
        output_path (str): Directory to save the new model and tokenizer.
    """
    print(f"Loading base model and tokenizer from {base_model_path}...")
    # 1. Load the base model and tokenizer
    base_tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16, # Use bfloat16 for memory efficiency
        device_map="auto"
    )

    print(f"Loading custom Tibetan tokenizer from {custom_tokenizer_path}...")
    # 2. Load your custom-trained tokenizer
    custom_tokenizer = AutoTokenizer.from_pretrained(custom_tokenizer_path)

    # 3. Get the list of new tokens from your custom tokenizer
    new_tokens = list(custom_tokenizer.get_vocab().keys())
    print(f"Found {len(new_tokens)} tokens in the custom tokenizer.")

    # 4. Add new tokens to the base tokenizer
    # The `add_tokens` method is smart and will only add tokens that
    # are not already in the base tokenizer's vocabulary.
    num_added_tokens = base_tokenizer.add_tokens(new_tokens)
    print(f"Added {num_added_tokens} new tokens to the base tokenizer.")

    # 5. Resize the model's token embeddings
    # This is a crucial step! The model's embedding matrix needs to be
    # expanded to accommodate the new vocabulary size.
    new_vocab_size = len(base_tokenizer)
    base_model.resize_token_embeddings(new_vocab_size)
    print(f"Resized model token embeddings to: {new_vocab_size}")

    # Optional but recommended: Initialize the new token embeddings
    # This can provide a better starting point for training.
    # Here, we initialize new embeddings with the average of the old ones.
    input_embeddings = base_model.get_input_embeddings().weight.data
    output_embeddings = base_model.get_output_embeddings().weight.data
    
    avg_input_embedding = input_embeddings[:-num_added_tokens].mean(dim=0, keepdim=True)
    avg_output_embedding = output_embeddings[:-num_added_tokens].mean(dim=0, keepdim=True)
    
    input_embeddings[-num_added_tokens:] = avg_input_embedding
    output_embeddings[-num_added_tokens:] = avg_output_embedding
    print("Initialized new token embeddings with the average of existing embeddings.")


    print(f"Saving new model and tokenizer to {output_path}...")
    # 6. Save the new, merged tokenizer and the resized model
    base_tokenizer.save_pretrained(output_path)
    base_model.save_pretrained(output_path)
    
    print("Merge complete.")


if __name__ == '__main__':
    # --- Configuration ---
    # The Hugging Face ID for the base model you plan to use
    BASE_MODEL = "google/gemma-2-9b" # Example, replace with your Gemma 3 model ID

    # The Hugging Face ID for the custom tokenizer
    CUSTOM_TOKENIZER = "openpecha/Bo_bpe"
    
    # A new directory where the final, merged model and tokenizer will be saved
    OUTPUT_DIR = "models/gemma3-tibetan-base"
    # --- End of Configuration ---
    
    merge_tokenizer_and_model(
        base_model_path=BASE_MODEL,
        custom_tokenizer_path=CUSTOM_TOKENIZER,
        output_path=OUTPUT_DIR
    )
