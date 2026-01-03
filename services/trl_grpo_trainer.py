"""Hugging Face TRL GRPO trainer integration."""
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

# Try to import TRL and related libraries
try:
    from trl import GRPOConfig, GRPOTrainer
    from transformers import TrainingArguments
    TRL_AVAILABLE = True
except ImportError:
    TRL_AVAILABLE = False
    print("TRL not available. Install with: pip install trl transformers")

try:
    from datasets import Dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False

from services.grpo_dataset_adapter import GRPODatasetAdapter
from services.grpo_reward_function import GRPORewardFunction, create_reward_function
from services.reward_calculator import RewardCalculator
from config.training_config import GRPOTrainingConfig, FineTuningConfig


class TRLGRPOTrainer:
    """GRPO trainer using Hugging Face TRL library."""
    
    def __init__(
        self,
        model,
        tokenizer,
        output_dir: Optional[str] = None,
        reward_function: Optional[GRPORewardFunction] = None,
        training_config: Optional[GRPOTrainingConfig] = None,
        config_overrides: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize TRL GRPO trainer.
        
        Args:
            model: Hugging Face model (AutoModelForCausalLM)
            tokenizer: Hugging Face tokenizer
            output_dir: Optional directory to save trained model (overrides config)
            reward_function: Reward function for evaluating completions
            training_config: GRPOTrainingConfig instance (uses default if None)
            config_overrides: Optional dict to override specific config values
        """
        if not TRL_AVAILABLE:
            raise ImportError("TRL not available. Install with: pip install trl transformers")
        
        self.model = model
        self.tokenizer = tokenizer
        
        # Load training configuration
        if training_config is None:
            from config.training_config import fine_tuning_config
            training_config = fine_tuning_config.grpo_config
        
        # Override output_dir if provided
        if output_dir:
            training_config.output_dir = output_dir
        
        # Apply config overrides if provided
        if config_overrides:
            for key, value in config_overrides.items():
                if hasattr(training_config, key):
                    setattr(training_config, key, value)
        
        self.output_dir = Path(training_config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create reward function if not provided
        if reward_function is None:
            reward_calculator = RewardCalculator()
            reward_function = create_reward_function(reward_calculator)
        self.reward_function = reward_function
        
        # Convert config to dict for GRPOConfig
        config_dict = training_config.to_dict()
        config_dict["output_dir"] = str(self.output_dir)  # Ensure path is string
        
        # Create GRPO config
        self.grpo_config = GRPOConfig(**config_dict)
        self.training_config = training_config
        
        # Trainer will be initialized when dataset is provided
        self.trainer = None
    
    def prepare_dataset(
        self,
        episodes: List[Dict[str, Any]],
        state_to_prompt_fn: Optional[callable] = None
    ) -> Dataset:
        """
        Prepare dataset from episodes.
        
        Args:
            episodes: List of episode dictionaries
            state_to_prompt_fn: Optional function to convert state to prompt
            
        Returns:
            Hugging Face Dataset
        """
        if not DATASETS_AVAILABLE:
            raise ImportError("Datasets not available. Install with: pip install datasets")
        
        # Initialize adapter with vision model for visual descriptions
        from config.settings import settings
        vision_model = getattr(settings, 'vlm_vision_model', 'openai/clip-vit-base-patch32')
        device = getattr(settings, 'llm_device', 'cpu')
        
        adapter = GRPODatasetAdapter(vision_model=vision_model, device=device)
        dataset = adapter.episodes_to_dataset(
            episodes,
            state_to_prompt_fn=state_to_prompt_fn
        )
        return dataset
    
    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None
    ) -> Dict[str, Any]:
        """
        Train model using GRPO.
        
        Args:
            train_dataset: Training dataset with "prompt" field
            eval_dataset: Optional evaluation dataset
            
        Returns:
            Training metrics dictionary
        """
        if not DATASETS_AVAILABLE:
            raise ImportError("Datasets not available")
        
        # Initialize trainer
        self.trainer = GRPOTrainer(
            model=self.model,
            args=self.grpo_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            reward_funcs=self.reward_function,  # TRL expects reward_funcs (can be callable or dict)
        )
        
        # Train
        print("Starting GRPO training...")
        train_result = self.trainer.train()
        
        # Save final model
        self.trainer.save_model(str(self.output_dir))
        self.tokenizer.save_pretrained(str(self.output_dir))
        
        print(f"Training completed. Model saved to {self.output_dir}")
        
        return {
            "train_loss": train_result.training_loss if hasattr(train_result, 'training_loss') else None,
            "train_runtime": train_result.metrics.get("train_runtime", 0) if hasattr(train_result, 'metrics') else None,
            "train_samples_per_second": train_result.metrics.get("train_samples_per_second", 0) if hasattr(train_result, 'metrics') else None,
            "output_dir": str(self.output_dir)
        }
    
    def save_model(self, path: Optional[str] = None):
        """
        Save model and tokenizer.
        
        Args:
            path: Optional path to save (defaults to output_dir)
        """
        save_path = Path(path) if path else self.output_dir
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.trainer:
            self.trainer.save_model(str(save_path))
        else:
            self.model.save_pretrained(str(save_path))
        
        self.tokenizer.save_pretrained(str(save_path))
        print(f"Model saved to {save_path}")
    
    def get_trainer(self) -> Optional[GRPOTrainer]:
        """Get the underlying TRL trainer instance."""
        return self.trainer

