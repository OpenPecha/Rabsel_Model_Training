import argparse
import json
import os
from typing import Dict, Any

# Make sure you have llama-factory installed.
# pip install "llama-factory[full] @ git+https://github.com/hiyouga/LLaMA-Factory.git"
from llmtuner.train.tuner import run_exp


def prepare_dataset(dataset_dir: str) -> str:
    """
    Prepares the dataset configuration for LLaMA Factory.

    It scans the `dataset_dir` for `.txt` files and creates a `dataset_info.json`
    file in that directory. This file is required by LLaMA Factory to handle custom datasets.

    Args:
        dataset_dir (str): The directory containing the training text files.

    Returns:
        str: The name of the custom dataset defined in `dataset_info.json`.
        
    Raises:
        ValueError: If no .txt files are found in the dataset directory.
    """
    txt_files = [f for f in os.listdir(dataset_dir) if f.endswith(".txt")]
    if not txt_files:
        raise ValueError(f"No .txt files found in {dataset_dir}")

    dataset_name = "custom_pretraining_dataset"
    dataset_info = {
        dataset_name: {
            "file_name": txt_files
        }
    }

    dataset_info_path = os.path.join(dataset_dir, "dataset_info.json")
    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=4)
    
    print(f"Generated `dataset_info.json` at {dataset_info_path}")

    return dataset_name


def run_pretraining(model_path: str, dataset_dir: str, output_dir: str, training_params: Dict[str, Any]):
    """
    Starts the continuous pre-training process using LLaMA Factory.

    Args:
        model_path (str): Path to the base model with the merged tokenizer.
        dataset_dir (str): Directory containing training data and `dataset_info.json`.
        output_dir (str): Directory where the pre-trained model will be saved.
        training_params (Dict[str, Any]): Dictionary of extra training parameters.
    """
    dataset_name = prepare_dataset(dataset_dir)

    training_args = {
        # --- Model arguments ---
        "model_name_or_path": model_path,
        
        # --- Stage arguments ---
        "stage": "pt",
        "do_train": True,
        
        # --- Dataset arguments ---
        "dataset": dataset_name,
        "dataset_dir": dataset_dir,
        
        # --- Finetuning arguments ---
        "finetuning_type": "full",
        
        # --- Training arguments ---
        "output_dir": output_dir,
        "overwrite_output_dir": True,
        "per_device_train_batch_size": training_params.get("batch_size", 1),
        "gradient_accumulation_steps": training_params.get("grad_accum", 8),
        "lr_scheduler_type": "cosine",
        "logging_steps": 10,
        "save_steps": 100,
        "learning_rate": training_params.get("lr", 5e-5),
        "warmup_ratio": training_params.get("warmup_ratio", 0.1),
        "max_grad_norm": training_params.get("max_grad_norm", 1.0),
        "num_train_epochs": training_params.get("epochs", 1.0),
        "plot_loss": True,
        "bf16": True, # Use bf16 for memory efficiency
        "deepspeed": training_params.get("deepspeed"),
    }

    print("--- Starting Continuous Pre-training ---")
    run_exp(training_args)
    print("--- Continuous Pre-training Finished ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continuous pre-training with LLaMA Factory.")
    
    parser.add_argument("--model_path", type=str, required=True, 
                        help="Path to the base model with merged tokenizer.")
    parser.add_argument("--dataset_dir", type=str, required=True, 
                        help="Directory with training .txt files.")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Directory to save the pre-trained model.")
    
    # Optional training parameters
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1, help="Per device train batch size.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio for the learning rate scheduler.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Maximum gradient norm for clipping.")
    parser.add_argument("--deepspeed", type=str, default="src/Rabsel_Model_Training/ds_config_zero_cp.json",
                        help="Path to the DeepSpeed config file.")

    args = parser.parse_args()

    # Pack optional training parameters into a dictionary
    params = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "warmup_ratio": args.warmup_ratio,
        "max_grad_norm": args.max_grad_norm,
        "deepspeed": args.deepspeed,
    }

    run_pretraining(
        model_path=args.model_path,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        training_params=params
    )
