"""Reward function for GRPO training with TRL."""
from typing import List, Dict, Any, Optional
import json
import re

# Try to import configuration
try:
    from config.training_config import RewardFunctionConfig, fine_tuning_config
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False


class GRPORewardFunction:
    """Reward function for evaluating model completions in GRPO training."""
    
    def __init__(
        self,
        reward_calculator=None,
        reward_config: Optional[Any] = None,
        base_reward_scale: Optional[float] = None
    ):
        """
        Initialize reward function.
        
        Args:
            reward_calculator: Optional RewardCalculator instance for action-level rewards
            reward_config: Optional RewardFunctionConfig instance
            base_reward_scale: Optional scaling factor for base rewards (deprecated, use reward_config)
        """
        self.reward_calculator = reward_calculator
        
        # Load configuration
        if reward_config is None and CONFIG_AVAILABLE:
            reward_config = fine_tuning_config.reward_config
        elif reward_config is None:
            # Fallback to default config class if available
            if CONFIG_AVAILABLE:
                reward_config = RewardFunctionConfig()
            else:
                # Create minimal config dict
                reward_config = type('Config', (), {
                    'base_reward_scale': base_reward_scale or 1.0,
                    'valid_json_reward': 0.3,
                    'action_type_reward': 0.2,
                    'field_presence_reward': 0.2,
                    'reasoning_reward': 0.1,
                    'action_reward_weight': 0.5,
                    'completion_length_min': 50,
                    'completion_length_max': 500,
                    'completion_length_reward': 0.1,
                    'repetition_penalty': -0.3,
                })()
        
        self.reward_config = reward_config
        self.base_reward_scale = getattr(reward_config, 'base_reward_scale', base_reward_scale or 1.0)
    
    def __call__(
        self,
        prompts: List[str],
        completions: List[str],
        **kwargs
    ) -> List[float]:
        """
        Calculate rewards for model completions.
        
        This function is called by TRL's GRPO trainer for each batch of
        prompts and their generated completions.
        
        Args:
            prompts: List of input prompts
            completions: List of model-generated completions
            **kwargs: Additional context (states, actions, etc.)
            
        Returns:
            List of reward values (one per completion)
        """
        rewards = []
        
        for prompt, completion in zip(prompts, completions):
            reward = self._calculate_reward(prompt, completion, **kwargs)
            rewards.append(reward)
        
        return rewards
    
    def _calculate_reward(
        self,
        prompt: str,
        completion: str,
        **kwargs
    ) -> float:
        """
        Calculate reward for a single prompt-completion pair.
        
        Args:
            prompt: Input prompt
            completion: Model completion
            **kwargs: Additional context
            
        Returns:
            Reward value
        """
        base_reward = 0.0
        
        # 1. Parse completion (should be JSON)
        try:
            parsed = self._parse_completion(completion)
            if parsed:
                base_reward += getattr(self.reward_config, 'valid_json_reward', 0.3)
        except:
            return -1.0  # Heavy penalty for invalid format
        
        # 2. Check if action is reasonable
        if parsed:
            action_type = parsed.get("action_type", "").lower()
            field = parsed.get("field", "")
            value = parsed.get("value", "")
            reasoning = parsed.get("reasoning", "")
            
            # Reward based on action quality
            if action_type in ["click", "type", "select", "navigate"]:
                base_reward += getattr(self.reward_config, 'action_type_reward', 0.2)
            
            if field:
                base_reward += getattr(self.reward_config, 'field_presence_reward', 0.2)
            
            if reasoning and len(reasoning) > 10:
                base_reward += getattr(self.reward_config, 'reasoning_reward', 0.1)
        
        # 3. Use reward calculator if available and we have action/state context
        if self.reward_calculator and "state" in kwargs and parsed:
            try:
                state = kwargs["state"]
                action = parsed
                
                # Calculate action reward using reward calculator
                action_reward = self.reward_calculator.calculate_reward(
                    state=state,
                    action=action,
                    success=True  # Assume success for now, could be refined
                )
                
                action_weight = getattr(self.reward_config, 'action_reward_weight', 0.5)
                base_reward += action_reward * action_weight
            except Exception as e:
                print(f"Error calculating action reward: {e}")
        
        # 4. Check completion quality
        completion_length = len(completion.strip())
        length_min = getattr(self.reward_config, 'completion_length_min', 50)
        length_max = getattr(self.reward_config, 'completion_length_max', 500)
        length_reward = getattr(self.reward_config, 'completion_length_reward', 0.1)
        
        if length_min <= completion_length <= length_max:
            base_reward += length_reward
        elif completion_length < 20:  # Too short
            base_reward -= 0.2
        elif completion_length > 1000:  # Too long
            base_reward -= 0.1
        
        # 5. Penalize repetitive or nonsensical output
        if self._is_repetitive(completion):
            repetition_penalty = getattr(self.reward_config, 'repetition_penalty', -0.3)
            base_reward += repetition_penalty
        
        # Scale and return
        return base_reward * self.base_reward_scale
    
    def _parse_completion(self, completion: str) -> Optional[Dict[str, Any]]:
        """
        Parse completion text to extract JSON action.
        
        Args:
            completion: Model completion text
            
        Returns:
            Parsed action dictionary or None
        """
        # Try to extract JSON from completion
        # Handle cases where completion might have extra text
        
        # Method 1: Try parsing entire completion as JSON
        try:
            return json.loads(completion.strip())
        except:
            pass
        
        # Method 2: Try to find JSON block
        json_match = re.search(r'\{[^{}]*\}', completion, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except:
                pass
        
        # Method 3: Try to find JSON-like structure
        # Extract key-value pairs
        action_type_match = re.search(r'"action_type"\s*:\s*"([^"]+)"', completion)
        field_match = re.search(r'"field"\s*:\s*"([^"]+)"', completion)
        value_match = re.search(r'"value"\s*:\s*"([^"]+)"', completion)
        reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]+)"', completion)
        
        if action_type_match or field_match:
            return {
                "action_type": action_type_match.group(1) if action_type_match else "",
                "field": field_match.group(1) if field_match else "",
                "value": value_match.group(1) if value_match else "",
                "reasoning": reasoning_match.group(1) if reasoning_match else ""
            }
        
        return None
    
    def _is_repetitive(self, text: str, threshold: float = 0.3) -> bool:
        """
        Check if text is repetitive.
        
        Args:
            text: Text to check
            threshold: Repetition threshold (0-1)
            
        Returns:
            True if text appears repetitive
        """
        words = text.lower().split()
        if len(words) < 10:
            return False
        
        # Check for repeated n-grams
        for n in [3, 4, 5]:
            ngrams = [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
            unique_ngrams = len(set(ngrams))
            total_ngrams = len(ngrams)
            
            if total_ngrams > 0:
                repetition_ratio = 1.0 - (unique_ngrams / total_ngrams)
                if repetition_ratio > threshold:
                    return True
        
        return False


def create_reward_function(
    reward_calculator=None,
    reward_config: Optional[Any] = None
) -> GRPORewardFunction:
    """
    Factory function to create a reward function.
    
    Args:
        reward_calculator: Optional RewardCalculator instance
        reward_config: Optional RewardFunctionConfig instance
        
    Returns:
        GRPORewardFunction instance
    """
    return GRPORewardFunction(
        reward_calculator=reward_calculator,
        reward_config=reward_config
    )

