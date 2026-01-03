"""Reward calculation for GRPO policy training."""
from typing import Dict, Any, Optional, List


class RewardCalculator:
    """Calculate rewards for browser automation actions."""
    
    @staticmethod
    def calculate_reward(
        action: Dict[str, Any],
        result: Dict[str, Any],
        state: Dict[str, Any],
        previous_state: Optional[Dict[str, Any]] = None
    ) -> float:
        """
        Calculate reward for an action.
        
        Args:
            action: Action that was taken
            result: Result of the action (from adapter)
            state: Current state after action
            previous_state: State before action (optional)
            
        Returns:
            Reward value (higher is better)
        """
        reward = 0.0
        
        # Base reward for successful action
        if result.get("success", False):
            reward += 1.0
        else:
            reward -= 2.0  # Penalty for failed action
            return reward
        
        # Reward for filling a field that needed to be filled
        field_path = action.get("field_path", "")
        hpi_fields = state.get("hpi_fields", {})
        filled_fields = state.get("filled_fields", set())
        
        if field_path in hpi_fields and field_path not in filled_fields:
            reward += 0.5
        
        # Bonus for completing all fields
        if previous_state:
            prev_unfilled = len(previous_state.get("hpi_fields", {}))
            curr_unfilled = len(state.get("hpi_fields", {}))
            
            if curr_unfilled < prev_unfilled:
                reward += 0.3 * (prev_unfilled - curr_unfilled)  # Progress reward
        
        # Penalty for overwriting existing data (if safe mode)
        if result.get("existing_value") and result.get("overwrote", False):
            reward -= 1.0
        
        # Efficiency reward (fewer actions to complete)
        if len(filled_fields) == len(hpi_fields) + len(state.get("filled_fields", set())):
            reward += 2.0  # Completion bonus
        
        # Normalize reward to [-5, 5] range
        return max(-5.0, min(5.0, reward))
    
    @staticmethod
    def calculate_episode_reward(
        episode_actions: List[Dict[str, Any]],
        episode_results: List[Dict[str, Any]],
        final_state: Dict[str, Any]
    ) -> float:
        """
        Calculate total reward for an episode.
        
        Args:
            episode_actions: List of actions taken
            episode_results: List of results
            final_state: Final state after episode
            
        Returns:
            Total episode reward
        """
        total_reward = 0.0
        
        # Sum of individual action rewards
        for action, result in zip(episode_actions, episode_results):
            reward = RewardCalculator.calculate_reward(action, result, final_state)
            total_reward += reward
        
        # Completion bonus
        hpi_fields = final_state.get("hpi_fields", {})
        filled_fields = final_state.get("filled_fields", set())
        
        completion_rate = len(filled_fields) / max(len(hpi_fields), 1)
        if completion_rate >= 0.9:
            total_reward += 5.0  # High completion bonus
        
        return total_reward

