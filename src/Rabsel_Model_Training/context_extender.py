import argparse
import json
import os
from typing import Dict, Any

# Make sure you have llama-factory installed.
# pip install "llama-factory[full] @ git+https://github.com/hiyouga/LLaMA-Factory.git"
from llmtuner.train.tuner import run_exp


def prepare_long_context_dataset(dataset_dir: str) -> str:
    """
    Prepares the dataset configuration for LLaMA Factory for long-context training.

    It scans the `dataset_dir` for `.txt` files and creates a `dataset_info.json`
    file in that directory. This file is required by LLaMA Factory to handle custom datasets.

    Args:
        dataset_dir (str): The directory containing the long-document training text files.

    Returns:
        str: The name of the custom dataset defined in `dataset_info.json`.
        
    Raises:
        ValueError: If no .txt files are found in the dataset directory.
    """
    txt_files = [f for f in os.listdir(dataset_dir) if f.endswith(".txt")]
    if not txt_files:
        raise ValueError(f"No .txt files found in {dataset_dir}")

    dataset_name = "long_context_pretraining_dataset"
    dataset_info = {
        dataset_name: {
            "file_name": txt_files
        }
    }

    dataset_info_path = os.path.join(dataset_dir, "dataset_info.json")
    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, indent=4)
    
    print(f"Generated `dataset_info.json` for long-context data at {dataset_info_path}")

    return dataset_name


def run_long_context_pretraining(model_path: str, dataset_dir: str, output_dir: str, training_params: Dict[str, Any]):
    """
    Starts the long-context continuous pre-training process using LLaMA Factory.

    Args:
        model_path (str): Path to the pre-trained model from the first stage.
        dataset_dir (str): Directory containing long-document training data.
        output_dir (str): Directory where the final long-context model will be saved.
        training_params (Dict[str, Any]): Dictionary of extra training parameters.
    """
    dataset_name = prepare_long_context_dataset(dataset_dir)

    training_args = {
        # --- Model arguments ---
        "model_name_or_path": model_path,
        "rope_scaling": training_params.get("rope_scaling", "dynamic"),
        "rope_theta": training_params.get("rope_theta", 1000000),
        "model_max_length": training_params.get("max_length", 32768),
        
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
        "learning_rate": training_params.get("lr", 1e-5), 
        "max_steps": training_params.get("max_steps", 1000),
        "plot_loss": True,
        "bf16": True,
        "deepspeed": training_params.get("deepspeed"),
    }

    print("--- Starting Long-Context Pre-training ---")
    run_exp(training_args)
    print("--- Long-Context Pre-training Finished ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Long-context pre-training with LLaMA Factory.")
    
    parser.add_argument("--model_path", type=str, required=True, 
                        help="Path to the pre-trained model from the first stage.")
    parser.add_argument("--dataset_dir", type=str, required=True, 
                        help="Directory with long-document training .txt files.")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Directory to save the final long-context model.")
    
    # Optional training parameters
    # Note: Global batch size = batch_size * grad_accum * num_gpus.
    # To achieve a global batch size of 128 on a single GPU, you might use --batch_size 1 --grad_accum 128.
    parser.add_argument("--batch_size", type=int, default=1, help="Per device train batch size.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for the second stage.")
    parser.add_argument("--rope_scaling", type=str, default="dynamic", choices=["dynamic", "linear"],
                        help="RoPE scaling strategy for context extension.")
    parser.add_argument("--rope_theta", type=float, default=1000000, help="RoPE theta parameter.")
    parser.add_argument("--max_length", type=int, default=32768, 
                        help="The maximum context length for the model.")
    parser.add_argument("--max_steps", type=int, default=1000, help="Number of training steps.")
    parser.add_argument("--deepspeed", type=str, default="src/Rabsel_Model_Training/ds_config_zero_ce.json",
                        help="Path to the DeepSpeed config file.")
    
    args = parser.parse_args()

    # Pack optional training parameters into a dictionary
    params = {
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "rope_scaling": args.rope_scaling,
        "rope_theta": args.rope_theta,
        "max_length": args.max_length,
        "max_steps": args.max_steps,
        "deepspeed": args.deepspeed
    }

    run_long_context_pretraining(
        model_path=args.model_path,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        training_params=params
    )
