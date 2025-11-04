<h1 align="center">
  <br>
  <a href="https://openpecha.org"><img src="https://avatars.githubusercontent.com/u/82142807?s=400&u=19e108a15566f3a1449bafb03b8dd706a72aebcd&v=4" alt="OpenPecha" width="150"></a>
  <br>
</h1>

# Rabsel Model Training

A comprehensive framework for training large language models, including tokenizer merging, continuous pre-training, context window extension, and supervised fine-tuning.

## Installation

To get started with the Rabsel Model Training framework, clone the repository and install the required dependencies.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/OpenPecha/Rabsel_Model_Training.git
    cd Rabsel_Model_Training
    ```

2.  **Install dependencies:**
    This project uses `pyproject.toml` to manage dependencies. You can install them using `pip`. It is highly recommended to use a virtual environment.
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -e .
    ```
    This will install all the necessary libraries, including `torch`, `transformers`, `deepspeed`, and `llama-factory`.

## Programmatic Usage

The training process is divided into several stages, each with its own script.

### 1. Merge Tokenizer

This script merges a custom tokenizer with a base model.

**Usage:**
```bash
python src/Rabsel_Model_Training/merge_tokenizer.py
```
You can configure the `BASE_MODEL`, `CUSTOM_TOKENIZER` (from Hugging Face Hub), and `OUTPUT_DIR` directly in the script.

### 2. Continuous Pre-training

This script performs continuous pre-training on the model with the merged tokenizer.

**Usage:**
```bash
python src/Rabsel_Model_Training/continous_pretraining.py \
    --model_path <path_to_merged_model> \
    --dataset_dir <path_to_pretraining_data> \
    --output_dir <path_to_output_model> \
    --batch_size <per_device_batch_size> \
    --grad_accum <gradient_accumulation_steps> \
    --lr <learning_rate>
```

### 3. Context Window Extension

This script extends the context window of the pre-trained model.

**Usage:**
```bash
deepspeed --num_gpus <num_gpus> src/Rabsel_Model_Training/context_extender.py \
    --model_path <path_to_pretrained_model> \
    --dataset_dir <path_to_long_context_data> \
    --output_dir <path_to_output_long_context_model> \
    --max_length 32768 \
    --rope_scaling dynamic \
    --lr 1e-5
```

### 4. Supervised Fine-tuning

This script performs supervised fine-tuning on the long-context model.

**Usage:**
```bash
deepspeed --num_gpus <num_gpus> src/Rabsel_Model_Training/supervised_finetune.py \
    --model_path <path_to_long_context_model> \
    --dataset_name <your_sft_dataset_name> \
    --dataset_dir <path_to_sft_data> \
    --output_dir <path_to_final_model> \
    --epochs 3 \
    --lr 2e-5
```

## Implementation

The model training is structured in a sequential, multi-stage process:

1.  **Tokenizer Merging**: We start by merging a custom-trained Tibetan tokenizer from the Hugging Face Hub (`openpecha/Bo_bpe`) with a powerful base model like `google/gemma-3-7b`. This ensures the model can effectively process and understand Tibetan text.

2.  **Continuous Pre-training**: The model with the new tokenizer undergoes continuous pre-training on a balanced, multilingual dataset (Tibetan, Chinese, English). This stage adapts the model to the new vocabulary and the specific domains of the training data. The training is optimized using DeepSpeed ZeRO cp(continual pre-training).

3.  **Context Window Extension**: To handle longer documents, we continue pre-training the model on a specialized dataset of long-form texts. This stage extends the model's context window to 32K tokens using techniques like RoPE scaling with a `theta` of 1,000,000. This stage is optimized with DeepSpeed ZeRO ce(context extension).

4.  **Supervised Fine-tuning (SFT)**: The final stage involves fine-tuning the model on a multilingual instruction dataset. We use a packed dataset for efficiency and compute loss only on the assistant's response tokens to improve instruction-following capabilities.

## Contributing

Contributions are welcome! If you'd like to help out, please check out our [contributing guidelines](/CONTRIBUTING.md).

## How to get help

If you have questions or encounter issues, you can:
*   File an issue on our GitHub repository.
*   Email us at openpecha[at]gmail.com.
*   Join our [Discord server](https://discord.com/invite/7GFpPFSTeA).

## License

This project is licensed under the [MIT License](/LICENSE.md).
