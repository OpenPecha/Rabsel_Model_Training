import argparse
from typing import Dict, Any

# Make sure you have llama-factory installed.
# pip install "llama-factory[full] @ git+https://github.com/hiyouga/LLaMA-Factory.git"
from llmtuner.train.tuner import run_exp


def run_supervised_finetuning(
    model_path: str,
    dataset_name: str,
    dataset_dir: str,
    output_dir: str,
    training_params: Dict[str, Any]
):
    """
    Starts the supervised fine-tuning process using LLaMA Factory.

    Args:
        model_path (str): Path to the continually pre-trained model.
        dataset_name (str): The name of the dataset specified in `dataset_info.json`.
        dataset_dir (str): Directory containing the instruction dataset and `dataset_info.json`.
        output_dir (str): Directory where the fine-tuned model will be saved.
        training_params (Dict[str, Any]): Dictionary of extra training parameters.
    """
    # LLaMA Factory's SFT stage automatically handles loss masking on prompt/instruction tokens
    # when a template is used. The loss is computed only on the completion/response part.
    training_args = {
        # --- Model arguments ---
        "model_name_or_path": model_path,
        
        # --- Stage arguments ---
        "stage": "sft",
        "do_train": True,
        
        # --- Dataset arguments ---
        "dataset": dataset_name,
        "dataset_dir": dataset_dir,
        "template": training_params.get("template", "default"),
        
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
        "learning_rate": training_params.get("lr", 2e-5),
        "num_train_epochs": training_params.get("epochs", 3.0),
        "plot_loss": True,
        "bf16": True,
        "packing": training_params.get("packing", True), # Use packed dataset
        "deepspeed": training_params.get("deepspeed"),
    }

    print("--- Starting Supervised Fine-tuning ---")
    run_exp(training_args)
    print("--- Supervised Fine-tuning Finished ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Supervised fine-tuning with LLaMA Factory.")
    
    parser.add_argument("--model_path", type=str, required=True, 
                        help="Path to the continually pre-trained model.")
    parser.add_argument("--dataset_name", type=str, required=True,
                        help="The name of the dataset defined in your `dataset_info.json` file.")
    parser.add_argument("--dataset_dir", type=str, required=True, 
                        help="Directory with the instruction dataset files and `dataset_info.json`.")
    parser.add_argument("--output_dir", type=str, required=True, 
                        help="Directory to save the fine-tuned model.")
    
    # Optional training parameters
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=1, help="Per device train batch size.")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for SFT.")
    parser.add_argument("--template", type=str, default="default", help="The prompt template to use.")
    parser.add_argument("--no_packing", action="store_true", help="Disable using a packed dataset.")
    parser.add_argument("--deepspeed", type=str, default="src/Rabsel_Model_Training/ds_config_zero_cp.json",
                        help="Path to the DeepSpeed config file.")

    args = parser.parse_args()

    # Pack optional training parameters into a dictionary
    params = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "template": args.template,
        "packing": not args.no_packing,
        "deepspeed": args.deepspeed,
    }

    run_supervised_finetuning(
        model_path=args.model_path,
        dataset_name=args.dataset_name,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        training_params=params
    )
