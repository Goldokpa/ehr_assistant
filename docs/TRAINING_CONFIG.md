# Fine-Tuning Configuration Guide

This document describes how to configure fine-tuning parameters for GRPO training. All configuration is separated from logic in `config/training_config.py`.

## Overview

Fine-tuning configuration is organized into several categories:

1. **GRPOTrainingConfig**: Training hyperparameters (learning rate, batch size, etc.)
2. **PEFTConfig**: Parameter-Efficient Fine-Tuning (LoRA) settings
3. **EpisodeCollectionConfig**: Episode collection and exploration settings
4. **RewardFunctionConfig**: Reward function parameters

## Configuration Classes

### GRPOTrainingConfig

Training parameters for GRPO algorithm:

```python
from config.training_config import GRPOTrainingConfig

config = GRPOTrainingConfig(
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    learning_rate=5.0e-6,
    lr_scheduler_type="cosine",
    warmup_steps=100,
    max_length=512,
    max_prompt_length=256,
    fp16=False,  # Enable for older GPUs
    bf16=False,  # Enable for A100/H100
    gradient_checkpointing=True,
)
```

**Key Parameters:**
- `num_train_epochs`: Number of training epochs
- `per_device_train_batch_size`: Batch size per device
- `learning_rate`: Learning rate (typically 1e-6 to 1e-5)
- `max_length`: Maximum sequence length
- `fp16`/`bf16`: Mixed precision training

### PEFTConfig

LoRA configuration for parameter-efficient fine-tuning:

```python
from config.training_config import PEFTConfig

peft_config = PEFTConfig(
    use_peft=True,
    r=16,  # LoRA rank
    lora_alpha=32,  # LoRA alpha
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"],  # Modules to apply LoRA to
)
```

**Benefits:**
- Reduces memory usage
- Faster training
- Smaller checkpoint files

### EpisodeCollectionConfig

Configuration for collecting training episodes:

```python
from config.training_config import EpisodeCollectionConfig

episode_config = EpisodeCollectionConfig(
    num_episodes=50,
    max_steps_per_episode=100,
    epochs_per_batch=5,
    exploration_rate=0.5,  # 0.0 = always exploit, 1.0 = always explore
    use_policy_after_episodes=10,  # Start using policy after N episodes
)
```

### RewardFunctionConfig

Reward function tuning parameters:

```python
from config.training_config import RewardFunctionConfig

reward_config = RewardFunctionConfig(
    base_reward_scale=1.0,
    valid_json_reward=0.3,
    action_type_reward=0.2,
    field_presence_reward=0.2,
    reasoning_reward=0.1,
    action_reward_weight=0.5,
)
```

## Using Configuration

### Default Configuration

The system uses default configurations automatically:

```python
from services.trainer import trainer

# Uses default config from config.training_config
result = await trainer.train_on_simulated_ehr(ehr_url="http://localhost:8080")
```

### Custom Configuration

Create and use a custom configuration:

```python
from config.training_config import FineTuningConfig, GRPOTrainingConfig, PEFTConfig
from services.trainer import PolicyTrainer

# Create custom training config
training_config = GRPOTrainingConfig(
    num_train_epochs=5,
    learning_rate=1e-5,
    per_device_train_batch_size=8,
)

# Create custom PEFT config
peft_config = PEFTConfig(
    use_peft=True,
    r=32,
    lora_alpha=64,
)

# Create fine-tuning config
fine_tuning_config = FineTuningConfig(
    model_name_or_path="microsoft/Phi-3-medium-4k-instruct",
    device="cuda",
    grpo_config=training_config,
    peft_config=peft_config,
)

# Update global config (or pass to trainer)
from config.training_config import fine_tuning_config as global_config
global_config.grpo_config = training_config
global_config.peft_config = peft_config
```

### Programmatic Overrides

Override specific parameters:

```python
from config.training_config import fine_tuning_config

# Update specific parameters
fine_tuning_config.update_grpo_config(
    learning_rate=1e-5,
    num_train_epochs=10
)

fine_tuning_config.update_peft_config(
    use_peft=True,
    r=16
)

fine_tuning_config.update_reward_config(
    base_reward_scale=1.5
)
```

## Environment Variables

Some configuration can be set via environment variables (in `.env`):

```env
# Model
HUGGINGFACE_MODEL_NAME=microsoft/Phi-3-mini-4k-instruct
LLM_DEVICE=cuda

# Training
USE_HF_GRPO_TRAINER=true
MODEL_OUTPUT_DIR=models/my_trained_model
```

Note: Most training parameters should be configured programmatically for better control.

## Configuration Best Practices

### 1. Start with Defaults

Begin with default configurations and tune based on results:

```python
# Use defaults first
result = await trainer.train_on_simulated_ehr(ehr_url)

# Analyze results, then tune
fine_tuning_config.update_grpo_config(learning_rate=1e-5)
```

### 2. Use PEFT for Large Models

Enable PEFT when training large models or with limited GPU memory:

```python
fine_tuning_config.update_peft_config(
    use_peft=True,
    r=16,
    lora_alpha=32
)
```

### 3. Tune Reward Function

Adjust reward weights based on your specific task:

```python
fine_tuning_config.update_reward_config(
    action_type_reward=0.3,  # Increase if action type is critical
    reasoning_reward=0.2,     # Increase if reasoning is important
)
```

### 4. Optimize for Hardware

Adjust batch size and precision based on your hardware:

```python
# For GPU with limited memory
fine_tuning_config.update_grpo_config(
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    fp16=True,
)

# For powerful GPU
fine_tuning_config.update_grpo_config(
    per_device_train_batch_size=16,
    bf16=True,  # If using A100/H100
)
```

## Example: Full Custom Training Setup

```python
from config.training_config import FineTuningConfig, GRPOTrainingConfig, PEFTConfig, EpisodeCollectionConfig
from services.trainer import PolicyTrainer

# Define all configurations
training_config = GRPOTrainingConfig(
    num_train_epochs=10,
    per_device_train_batch_size=8,
    learning_rate=5e-6,
    warmup_steps=200,
    max_length=1024,
    fp16=True,
)

peft_config = PEFTConfig(
    use_peft=True,
    r=32,
    lora_alpha=64,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

episode_config = EpisodeCollectionConfig(
    num_episodes=100,
    max_steps_per_episode=150,
    exploration_rate=0.3,
)

# Create fine-tuning config
config = FineTuningConfig(
    model_name_or_path="microsoft/Phi-3-medium-4k-instruct",
    device="cuda",
    grpo_config=training_config,
    peft_config=peft_config,
    episode_config=episode_config,
)

# Update global config
from config.training_config import fine_tuning_config
fine_tuning_config.grpo_config = training_config
fine_tuning_config.peft_config = peft_config
fine_tuning_config.episode_config = episode_config
fine_tuning_config.model_name_or_path = config.model_name_or_path
fine_tuning_config.device = config.device

# Train
trainer = PolicyTrainer()
result = await trainer.train_on_simulated_ehr(ehr_url="http://localhost:8080")
```

## Troubleshooting

### Out of Memory

Reduce batch size or enable PEFT:

```python
fine_tuning_config.update_grpo_config(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
)
fine_tuning_config.update_peft_config(use_peft=True)
```

### Slow Training

Increase batch size or use GPU:

```python
fine_tuning_config.device = "cuda"
fine_tuning_config.update_grpo_config(
    per_device_train_batch_size=16,
    fp16=True,
)
```

### Poor Results

Increase epochs or adjust learning rate:

```python
fine_tuning_config.update_grpo_config(
    num_train_epochs=10,
    learning_rate=1e-5,
)
```

## See Also

- [GRPO Training Guide](GRPO_TRAINING.md)
- [Configuration Reference](../config/training_config.py)



