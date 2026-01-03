"""Fine-tuning and training configuration parameters."""
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class GRPOTrainingConfig(BaseModel):
    """Configuration for GRPO training parameters."""
    
    # Training parameters
    num_train_epochs: int = Field(default=3, description="Number of training epochs")
    per_device_train_batch_size: int = Field(default=4, description="Batch size per device")
    gradient_accumulation_steps: int = Field(default=2, description="Gradient accumulation steps")
    learning_rate: float = Field(default=5.0e-6, description="Learning rate")
    lr_scheduler_type: str = Field(default="cosine", description="Learning rate scheduler type")
    warmup_steps: int = Field(default=100, description="Number of warmup steps")
    
    # Logging and saving
    logging_steps: int = Field(default=10, description="Log every N steps")
    save_steps: int = Field(default=500, description="Save checkpoint every N steps")
    save_total_limit: int = Field(default=3, description="Limit total number of checkpoints")
    evaluation_strategy: str = Field(default="no", description="Evaluation strategy")
    report_to: str  = Field(default="none", description="Logging tool (tensorboard, wandb, none)")
    
    # Model and sequence parameters
    max_length: int = Field(default=512, description="Maximum sequence length")
    max_prompt_length: int = Field(default=256, description="Maximum prompt length")
    remove_unused_columns: bool = Field(default=False, description="Remove unused columns from dataset")
    
    # Performance optimization
    gradient_checkpointing: bool = Field(default=True, description="Enable gradient checkpointing")
    fp16: bool = Field(default=False, description="Enable mixed precision (FP16) training")
    bf16: bool = Field(default=False, description="Enable mixed precision (BF16) training")
    
    # Output
    output_dir: str = Field(default="models/grpo_trained", description="Output directory for trained model")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary for TRL."""
        return {
            "num_train_epochs": self.num_train_epochs,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "lr_scheduler_type": self.lr_scheduler_type,
            "warmup_steps": self.warmup_steps,
            "logging_steps": self.logging_steps,
            "save_steps": self.save_steps,
            "save_total_limit": self.save_total_limit,
            "evaluation_strategy": self.evaluation_strategy,
            "report_to": self.report_to,
            "max_length": self.max_length,
            "max_prompt_length": self.max_prompt_length,
            "remove_unused_columns": self.remove_unused_columns,
            "gradient_checkpointing": self.gradient_checkpointing,
            "fp16": self.fp16,
            "bf16": self.bf16,
            "output_dir": self.output_dir,
        }


class PEFTConfig(BaseModel):
    """Configuration for Parameter-Efficient Fine-Tuning (PEFT/LoRA)."""
    
    use_peft: bool = Field(default=False, description="Enable PEFT/LoRA")
    peft_type: str = Field(default="lora", description="PEFT type (lora, prefix_tuning, etc.)")
    
    # LoRA parameters
    r: int = Field(default=16, description="LoRA rank")
    lora_alpha: int = Field(default=32, description="LoRA alpha parameter")
    lora_dropout: float = Field(default=0.1, description="LoRA dropout rate")
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "v_proj"],
        description="Target modules for LoRA"
    )
    bias: str = Field(default="none", description="Bias type (none, all, lora_only)")
    task_type: str = Field(default="CAUSAL_LM", description="Task type for PEFT")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for PEFT library."""
        return {
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "target_modules": self.target_modules,
            "lora_dropout": self.lora_dropout,
            "bias": self.bias,
            "task_type": self.task_type,
        }


class EpisodeCollectionConfig(BaseModel):
    """Configuration for episode collection during training."""
    
    num_episodes: int = Field(default=50, description="Number of episodes to collect")
    max_steps_per_episode: int = Field(default=100, description="Maximum steps per episode")
    epochs_per_batch: int = Field(default=5, description="Training epochs per batch of episodes")
    exploration_rate: float = Field(
        default=0.5,
        description="Rate of exploration vs exploitation (0.0 = always exploit, 1.0 = always explore)"
    )
    use_policy_after_episodes: int = Field(
        default=10,
        description="Start using policy after N initial exploration episodes"
    )


class RewardFunctionConfig(BaseModel):
    """Configuration for reward function parameters."""
    
    base_reward_scale: float = Field(default=1.0, description="Base reward scaling factor")
    valid_json_reward: float = Field(default=0.3, description="Reward for valid JSON format")
    action_type_reward: float = Field(default=0.2, description="Reward for valid action type")
    field_presence_reward: float = Field(default=0.2, description="Reward for field presence")
    reasoning_reward: float = Field(default=0.1, description="Reward for reasoning quality")
    action_reward_weight: float = Field(default=0.5, description="Weight for action-level rewards")
    completion_length_min: int = Field(default=50, description="Minimum completion length")
    completion_length_max: int = Field(default=500, description="Maximum completion length")
    completion_length_reward: float = Field(default=0.1, description="Reward for good length")
    repetition_penalty: float = Field(default=-0.3, description="Penalty for repetitive text")


class FineTuningConfig(BaseSettings):
    """Fine-tuning configuration loaded from environment variables."""
    
    # Model configuration
    model_name_or_path: str = Field(
        default="liquid-ai/LFM2-350M",
        description="Hugging Face model name or path (Liquid AI LFM2-350M)"
    )
    device: str = Field(default="cpu", description="Device for training (cpu, cuda)")
    use_hf_grpo_trainer: bool = Field(default=True, description="Use Hugging Face TRL GRPO trainer")
    
    # Training configurations (these are not loaded from env, use defaults or override programmatically)
    grpo_config: Optional[GRPOTrainingConfig] = None
    peft_config: Optional[PEFTConfig] = None
    episode_config: Optional[EpisodeCollectionConfig] = None
    reward_config: Optional[RewardFunctionConfig] = None
    
    # Paths
    model_output_dir: str = Field(
        default="models/grpo_trained",
        description="Output directory for trained models"
    )
    training_data_dir: str = Field(
        default="data/training",
        description="Directory for training data"
    )
    hf_home: Optional[str] = Field(
        default=None,
        description="Hugging Face cache directory (HF_HOME environment variable). If None, uses default ~/.cache/huggingface/"
    )
    
    model_config = BaseSettings.model_config
    
    def __init__(self, **kwargs):
        """Initialize with default configs if not provided."""
        super().__init__(**kwargs)
        
        # Initialize sub-configs if not provided
        if self.grpo_config is None:
            self.grpo_config = GRPOTrainingConfig()
        if self.peft_config is None:
            self.peft_config = PEFTConfig()
        if self.episode_config is None:
            self.episode_config = EpisodeCollectionConfig()
        if self.reward_config is None:
            self.reward_config = RewardFunctionConfig()
    
    @classmethod
    def from_env(cls) -> "FineTuningConfig":
        """Create configuration from environment variables."""
        return cls()
    
    def update_grpo_config(self, **kwargs) -> None:
        """Update GRPO training configuration."""
        for key, value in kwargs.items():
            if hasattr(self.grpo_config, key):
                setattr(self.grpo_config, key, value)
    
    def update_peft_config(self, **kwargs) -> None:
        """Update PEFT configuration."""
        for key, value in kwargs.items():
            if hasattr(self.peft_config, key):
                setattr(self.peft_config, key, value)
    
    def update_reward_config(self, **kwargs) -> None:
        """Update reward function configuration."""
        for key, value in kwargs.items():
            if hasattr(self.reward_config, key):
                setattr(self.reward_config, key, value)


# Global fine-tuning configuration instance
# Can be overridden by loading from environment or file
fine_tuning_config = FineTuningConfig.from_env()

