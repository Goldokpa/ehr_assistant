# GRPO Training with Hugging Face TRL

This document describes how to use Hugging Face's TRL library for Group Relative Policy Optimization (GRPO) training in the Voice EHR Assistant system.

## Overview

The system now supports training browser automation policies using Hugging Face's TRL (Transformers Reinforcement Learning) library, which provides a robust implementation of GRPO. This is the recommended approach for training production-ready policies.

## Architecture

### Components

1. **TRLGRPOTrainer** (`services/trl_grpo_trainer.py`): Main trainer class that wraps TRL's `GRPOTrainer`
2. **HFModelAdapter** (`models/hf_model_adapter.py`): Adapter for loading and managing Hugging Face models
3. **GRPODatasetAdapter** (`services/grpo_dataset_adapter.py`): Converts episode data to TRL dataset format
4. **GRPORewardFunction** (`services/grpo_reward_function.py`): Reward function for evaluating model completions
5. **PolicyTrainer** (`services/trainer.py`): Main trainer that orchestrates episode collection and training

### Workflow

```
1. Collect Episodes (BrowserGym/OpenEnv)
   ↓
2. Convert to Dataset (GRPODatasetAdapter)
   ↓
3. Train with TRL GRPO (TRLGRPOTrainer)
   ↓
4. Save Trained Model
```

## Setup

### 1. Install Dependencies

```bash
pip install transformers trl accelerate peft datasets
pip install browsergym openenv gymnasium
```

### 2. Configure Settings

In `.env`:

```env
USE_HF_GRPO_TRAINER=true
HUGGINGFACE_MODEL_NAME=microsoft/Phi-3-mini-4k-instruct
LLM_DEVICE=cpu  # or cuda for GPU
```

### 3. Available Models

You can use any Hugging Face transformer model. Recommended models:

- **Small/Edge**: `microsoft/Phi-3-mini-4k-instruct` (3.8B params)
- **Medium**: `microsoft/Phi-3-medium-4k-instruct` (14B params)
- **Large**: `meta-llama/Llama-3.1-8B-Instruct` (8B params)

For edge deployment, use smaller models like Phi-3-mini.

## Training

### Basic Training

```python
from services.trainer import trainer

# Collect episodes and train
result = await trainer.train_on_simulated_ehr(
    ehr_url="http://127.0.0.1:8080",
    num_episodes=50,
    epochs_per_batch=5
)
```

### Custom Training Configuration

You can customize training by modifying the trainer initialization:

```python
from services.trl_grpo_trainer import TRLGRPOTrainer
from models.hf_model_adapter import HFModelAdapter

# Load model
hf_adapter = HFModelAdapter(
    model_name_or_path="microsoft/Phi-3-mini-4k-instruct",
    device="cpu"
)

# Create trainer with custom config
trainer = TRLGRPOTrainer(
    model=hf_adapter.get_model(),
    tokenizer=hf_adapter.get_tokenizer(),
    output_dir="models/custom_training",
    training_config={
        "num_train_epochs": 5,
        "per_device_train_batch_size": 8,
        "learning_rate": 1.0e-5,
        "gradient_accumulation_steps": 4,
    }
)
```

## Reward Function

The reward function (`GRPORewardFunction`) evaluates model completions based on:

1. **Valid JSON Format** (+0.3): Rewards properly formatted JSON responses
2. **Action Type** (+0.2): Valid action types (click, type, select, navigate)
3. **Field Presence** (+0.2): Action includes target field
4. **Reasoning Quality** (+0.1): Action includes meaningful reasoning
5. **Action-Level Rewards** (variable): Integrated with `RewardCalculator` for task-specific rewards
6. **Completion Quality** (variable): Penalizes overly short/long or repetitive completions

## Dataset Format

Episodes are converted to prompts using the following format:

```
You are an AI assistant helping to fill EHR forms.
Current page: <URL>

HPI Fields to fill:
- onset: <value>
- location: <value>
- severity: [TO FILL]
...

Already filled fields: field1, field2
Available form fields: field1, field2, field3

Select the next action to take. Respond in JSON format with:
- action_type: Type of action (click, type, select, navigate)
- field: Field name to interact with
- value: Value to enter (if applicable)
- reasoning: Brief explanation
```

## Training Parameters

Key GRPO training parameters:

- **num_train_epochs**: Number of training epochs (default: 3)
- **per_device_train_batch_size**: Batch size per device (default: 4)
- **gradient_accumulation_steps**: Gradient accumulation steps (default: 2)
- **learning_rate**: Learning rate (default: 5.0e-6)
- **max_length**: Maximum sequence length (default: 512)
- **max_prompt_length**: Maximum prompt length (default: 256)

## PEFT/LoRA Support

For parameter-efficient fine-tuning, you can use LoRA:

```python
from models.hf_model_adapter import HFModelAdapter

hf_adapter = HFModelAdapter(
    model_name_or_path="microsoft/Phi-3-mini-4k-instruct",
    device="cpu",
    use_peft=True,
    peft_config={
        "r": 16,
        "lora_alpha": 32,
        "target_modules": ["q_proj", "v_proj"],
        "lora_dropout": 0.1,
    }
)
```

## Monitoring

Training metrics are logged and returned:

```python
result = await trainer.train_on_episodes(episodes)
print(f"Train loss: {result['train_loss']}")
print(f"Train runtime: {result['train_runtime']}")
print(f"Model saved to: {result['output_dir']}")
```

## Fallback Behavior

If TRL is not available, the system automatically falls back to custom GRPO training. This ensures training can proceed even without Hugging Face dependencies.

## Troubleshooting

### Out of Memory

- Reduce `per_device_train_batch_size`
- Enable `gradient_checkpointing`
- Use a smaller model
- Enable PEFT/LoRA to reduce trainable parameters

### Slow Training

- Use GPU (`LLM_DEVICE=cuda`)
- Increase `gradient_accumulation_steps` and reduce batch size
- Use mixed precision training (`fp16=True` or `bf16=True`)

### Poor Results

- Increase `num_train_epochs`
- Collect more diverse training episodes
- Tune reward function weights
- Use a larger model

## References

- [Hugging Face TRL Documentation](https://huggingface.co/docs/trl)
- [GRPO Paper](https://arxiv.org/abs/2402.03300)
- [TRL GitHub](https://github.com/huggingface/trl)



