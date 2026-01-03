"""Training infrastructure for GRPO policy model using BrowserGym/OpenEnv."""
import asyncio
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

from models.policy_model import get_policy_model
from services.reward_calculator import RewardCalculator
from models.hpi_schema import HPI

# Try to import TRL GRPO trainer
try:
    from services.trl_grpo_trainer import TRLGRPOTrainer
    from models.hf_model_adapter import HFModelAdapter
    TRL_AVAILABLE = True
except ImportError:
    TRL_AVAILABLE = False
    print("TRL GRPO trainer not available. Install with: pip install trl transformers")

# Import BrowserGym environment
try:
    from environments.ehr_browsergym_env import EHREnvironment, create_ehr_env
    BROWSERGYM_AVAILABLE = True
except ImportError:
    BROWSERGYM_AVAILABLE = False
    print("BrowserGym environment not available. Install: pip install browsergym openenv")
    # Fallback to direct browser automation
    from services.browser_automation import browser_automation_service


class PolicyTrainer:
    """Trainer for GRPO policy model using BrowserGym/OpenEnv environment."""
    
    def __init__(
        self,
        model_save_path: str = "models/liquid-ai-small/lfm2-350-policy.bin",
        use_browsergym: bool = True,
        use_hf_grpo: Optional[bool] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model_save_path: Path to save trained model
            use_browsergym: Whether to use BrowserGym (True) or direct browser automation (False)
            use_hf_grpo: Whether to use Hugging Face TRL GRPO trainer (None = auto-detect from settings)
        """
        from config.settings import settings
        
        self.model_save_path = model_save_path
        self.training_data = []
        self.use_browsergym = use_browsergym and BROWSERGYM_AVAILABLE
        
        # Determine whether to use HF GRPO
        if use_hf_grpo is None:
            use_hf_grpo = getattr(settings, 'use_hf_grpo_trainer', True)
        self.use_hf_grpo = use_hf_grpo and TRL_AVAILABLE
        
        if self.use_browsergym:
            print("Using BrowserGym/OpenEnv for RL training")
        else:
            print("Using direct browser automation for RL training")
        
        if self.use_hf_grpo:
            print("Using Hugging Face TRL GRPO trainer")
        else:
            print("Using custom GRPO training (TRL not available)")
        
        # Initialize TRL trainer if enabled
        self.trl_trainer = None
        if self.use_hf_grpo:
            self._init_trl_trainer()
    
    async def collect_episode(
        self,
        ehr_url: str,
        hpi: HPI,
        use_policy: bool = False,
        max_steps: int = 100
    ) -> Dict[str, Any]:
        """
        Collect one episode of interaction data using BrowserGym/OpenEnv.
        
        Args:
            ehr_url: URL of EHR (simulated or real)
            hpi: HPI structure to fill
            use_policy: Whether to use current policy (False for random/rule-based exploration)
            max_steps: Maximum steps per episode
            
        Returns:
            Episode data with states, actions, rewards
        """
        if self.use_browsergym:
            return await self._collect_episode_browsergym(ehr_url, hpi, use_policy, max_steps)
        else:
            return await self._collect_episode_direct(ehr_url, hpi, use_policy)
    
    async def _collect_episode_browsergym(
        self,
        ehr_url: str,
        hpi: HPI,
        use_policy: bool,
        max_steps: int
    ) -> Dict[str, Any]:
        """Collect episode using BrowserGym environment."""
        # Convert HPI to dictionary for environment
        hpi_dict = self._hpi_to_dict(hpi)
        
        # Create environment
        env = create_ehr_env(ehr_url, hpi_dict, headless=True)
        
        try:
            # Reset environment
            observation, info = env.reset(hpi_dict)
            
            policy_model = get_policy_model()
            episode_states = []
            episode_actions = []
            episode_rewards = []
            episode_old_probs = []
            
            done = False
            step_count = 0
            
            while not done and step_count < max_steps:
                # Get current state
                state = env.state()
                episode_states.append(state)
                
                # Select action using policy or exploration
                if use_policy and policy_model.model:
                    # Get candidate actions from BrowserGym observation
                    # BrowserGym provides action space, we need to map to our action format
                    action = self._policy_action_selection(state, policy_model, env)
                else:
                    # Exploration: use BrowserGym's action space sampling
                    action = env.env.action_space.sample()
                
                episode_actions.append(action)
                
                # Calculate old probability (for GRPO)
                if use_policy:
                    # Convert BrowserGym action to our action format for explainability
                    action_dict = self._browsergym_action_to_dict(action, state)
                    explainability = policy_model.get_explainability(state, action_dict)
                    episode_old_probs.append(explainability.get("confidence", 0.5))
                else:
                    episode_old_probs.append(0.5)  # Uniform probability for exploration
                
                # Execute action
                observation, reward, terminated, truncated, info = env.step(action)
                episode_rewards.append(float(reward))
                
                done = terminated or truncated
                step_count += 1
            
            # Get final episode data
            episode_data = env.get_episode_data()
            episode_data["old_probs"] = episode_old_probs
            
            return {
                "success": not done or step_count >= max_steps,
                "episode": episode_data,
                "steps": step_count,
                "total_reward": sum(episode_rewards)
            }
            
        finally:
            env.close()
    
    async def _collect_episode_direct(
        self,
        ehr_url: str,
        hpi: HPI,
        use_policy: bool
    ) -> Dict[str, Any]:
        """Collect episode using direct browser automation (fallback)."""
        # Navigate to EHR
        nav_result = await browser_automation_service.navigate_to_ehr(ehr_url)
        if not nav_result.get("success"):
            return {"error": "Failed to navigate to EHR"}
        
        # Fill HPI using policy or direct method
        result = await browser_automation_service.fill_hpi(
            hpi,
            session_id=f"train_{len(self.training_data)}",
            use_policy=use_policy
        )
        
        # Get episode data
        episode = browser_automation_service._last_episode
        
        if episode:
            # Calculate old probabilities (for GRPO)
            policy_model = get_policy_model()
            old_probs = []
            for state, action in zip(episode["states"], episode["actions"]):
                explainability = policy_model.get_explainability(state, action)
                old_probs.append(explainability.get("confidence", 0.5))
            
            episode["old_probs"] = old_probs
            
            return {
                "success": result.get("success", False),
                "episode": episode,
                "steps": result.get("steps", 0)
            }
        
        return {"error": "No episode data collected"}
    
    def _hpi_to_dict(self, hpi: HPI) -> Dict[str, Any]:
        """Convert HPI Pydantic model to dictionary."""
        return {
            "chief_complaint": hpi.chief_complaint,
            "hpi": {
                "onset": hpi.hpi.onset,
                "location": hpi.hpi.location,
                "duration": hpi.hpi.duration,
                "severity": hpi.hpi.severity,
                "characteristics": hpi.hpi.characteristics,
                "radiation": hpi.hpi.radiation,
                "aggravating_factors": hpi.hpi.aggravating_factors,
                "relieving_factors": hpi.hpi.relieving_factors,
                "timing": hpi.hpi.timing,
                "associated_symptoms": hpi.hpi.associated_symptoms,
            },
            "pmh": hpi.pmh,
            "medications": [
                {
                    "name": m.name,
                    "dosage": m.dosage,
                    "frequency": m.frequency
                }
                for m in (hpi.medications or [])
            ],
            "allergies": hpi.allergies,
        }
    
    def _policy_action_selection(
        self,
        state: Dict[str, Any],
        policy_model,
        env
    ) -> Any:
        """Select action using VLM policy model with MiniWoB++ observations."""
        # Extract MiniWoB++ observation from state
        miniwob_obs = state.get("miniwob_observation")
        if not miniwob_obs:
            # Fallback: create basic observation
            miniwob_obs = {
                "screenshot": None,
                "dom_elements": state.get("dom_elements", []),
                "utterance": state.get("hpi_data", {}).get("goal", "Fill EHR form"),
                "fields": ()
            }
        
        # Generate candidate actions (simplified - would need proper BrowserGym action mapping)
        # For now, create basic action candidates
        available_actions = self._generate_action_candidates(state, env)
        
        # Use Liquid AI direct action generation (preferred)
        if policy_model and hasattr(policy_model, 'generate_action'):
            try:
                action_result = policy_model.generate_action(miniwob_obs)
                action_dict = {
                    "type": action_result.get("action", "wait").upper(),
                    "selector": action_result.get("target", ""),
                    "value": action_result.get("value", ""),
                    "field_path": ""  # Will be mapped if needed
                }
                
                # Convert to BrowserGym action format
                if action_dict.get("type") != "WAIT":
                    return self._action_dict_to_browsergym(action_dict, env)
            except Exception as e:
                print(f"Error in direct action generation: {e}, falling back")
        
        # Fallback: Use candidate-based selection (for compatibility)
        if policy_model and hasattr(policy_model, 'predict_action'):
            try:
                result = policy_model.predict_action(miniwob_obs, available_actions)
                action_dict = result.get("action")
                if action_dict:
                    return self._action_dict_to_browsergym(action_dict, env)
            except Exception as e:
                print(f"Error in candidate-based selection: {e}")
        
        # Final fallback: sample from action space
        return env.env.action_space.sample()
    
    def _generate_action_candidates(
        self,
        state: Dict[str, Any],
        env
    ) -> List[Dict[str, Any]]:
        """Generate candidate actions from state."""
        actions = []
        hpi_data = state.get("hpi_data", {})
        hpi_fields = hpi_data.get("hpi", {})
        
        # Create actions for each HPI field
        for field_path, value in hpi_fields.items():
            if value:
                actions.append({
                    "type": "TYPE",
                    "field_path": field_path,
                    "selector": f"input[name*='{field_path}']",  # Simplified
                    "value": str(value)
                })
        
        return actions
    
    def _action_dict_to_browsergym(
        self,
        action_dict: Dict[str, Any],
        env
    ) -> Any:
        """Convert action dictionary to BrowserGym action format."""
        # BrowserGym uses ChatML format for actions
        action_type = action_dict.get("type", "TYPE")
        selector = action_dict.get("selector", "")
        value = action_dict.get("value", "")
        
        if action_type == "TYPE":
            return f"Type '{value}' into {selector}"
        elif action_type == "CLICK":
            return f"Click on {selector}"
        elif action_type == "SELECT":
            return f"Select '{value}' from {selector}"
        else:
            # Fallback to sampling
            return env.env.action_space.sample()
    
    def _browsergym_action_to_dict(
        self,
        action: Any,
        state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Convert BrowserGym action to our action dictionary format."""
        # BrowserGym actions are typically ChatML format or action dict
        # Convert to our format for explainability
        if isinstance(action, dict):
            return {
                "type": action.get("action_type", "UNKNOWN"),
                "field_path": action.get("field", ""),
                "selector": action.get("selector", ""),
                "value": action.get("value", "")
            }
        elif isinstance(action, str):
            return {
                "type": "CHAT",
                "field_path": "",
                "selector": "",
                "value": action
            }
        else:
            return {
                "type": "UNKNOWN",
                "field_path": "",
                "selector": "",
                "value": str(action)
            }
    
    def _init_trl_trainer(self):
        """Initialize TRL GRPO trainer with Hugging Face model."""
        if not TRL_AVAILABLE:
            return
        
        try:
            from config.training_config import fine_tuning_config
            
            # Get configuration from fine_tuning_config
            model_name = fine_tuning_config.model_name_or_path
            device = fine_tuning_config.device
            
            # Create HF model adapter with PEFT config
            hf_adapter = HFModelAdapter(
                model_name_or_path=model_name,
                device=device,
                use_peft=fine_tuning_config.peft_config.use_peft,
                peft_config=fine_tuning_config.peft_config.to_dict() if fine_tuning_config.peft_config.use_peft else None,
                hf_home=fine_tuning_config.hf_home
            )
            
            # Use output directory from config or model_save_path parent
            output_dir = fine_tuning_config.model_output_dir or str(Path(self.model_save_path).parent / "grpo_trained")
            
            # Create TRL trainer with configuration
            self.trl_trainer = TRLGRPOTrainer(
                model=hf_adapter.get_model(),
                tokenizer=hf_adapter.get_tokenizer(),
                output_dir=output_dir,
                training_config=fine_tuning_config.grpo_config
            )
            
            print(f"TRL GRPO trainer initialized with model: {model_name}")
            if fine_tuning_config.peft_config.use_peft:
                print(f"PEFT/LoRA enabled: r={fine_tuning_config.peft_config.r}, alpha={fine_tuning_config.peft_config.lora_alpha}")
        except Exception as e:
            print(f"Failed to initialize TRL trainer: {e}")
            print("Falling back to custom training")
            self.use_hf_grpo = False
            self.trl_trainer = None
    
    async def train_on_episodes(
        self,
        episodes: List[Dict[str, Any]],
        epochs: int = 10
    ) -> Dict[str, Any]:
        """
        Train policy model on collected episodes.
        
        Uses TRL GRPO trainer if available, otherwise falls back to custom training.
        
        Args:
            episodes: List of episode data
            epochs: Number of training epochs (for custom training)
            
        Returns:
            Training metrics
        """
        if not episodes:
            return {"error": "No episodes provided"}
        
        # Use TRL GRPO trainer if available
        if self.use_hf_grpo and self.trl_trainer:
            return await self._train_with_trl(episodes, epochs)
        else:
            return await self._train_custom(episodes, epochs)
    
    async def _train_with_trl(
        self,
        episodes: List[Dict[str, Any]],
        epochs: int
    ) -> Dict[str, Any]:
        """Train using TRL GRPO trainer."""
        try:
            # Prepare dataset
            train_dataset = self.trl_trainer.prepare_dataset(episodes)
            
            print(f"Prepared dataset with {len(train_dataset)} examples")
            
            # Train (TRL handles epochs internally)
            train_result = self.trl_trainer.train(train_dataset)
            
            # Save model
            self.trl_trainer.save_model()
            
            return {
                "method": "TRL GRPO",
                "total_samples": len(train_dataset),
                "train_loss": train_result.get("train_loss"),
                "train_runtime": train_result.get("train_runtime"),
                "output_dir": train_result.get("output_dir"),
                "metrics": train_result
            }
        except Exception as e:
            print(f"TRL training failed: {e}")
            print("Falling back to custom training")
            return await self._train_custom(episodes, epochs)
    
    async def _train_custom(
        self,
        episodes: List[Dict[str, Any]],
        epochs: int
    ) -> Dict[str, Any]:
        """Train using custom GRPO implementation (fallback)."""
        policy_model = get_policy_model()
        
        # Flatten episodes into states, actions, rewards, old_probs
        all_states = []
        all_actions = []
        all_rewards = []
        all_old_probs = []
        
        for episode_data in episodes:
            episode = episode_data.get("episode", {})
            states = episode.get("states", [])
            actions = episode.get("actions", [])
            rewards = episode.get("rewards", [])
            old_probs = episode.get("old_probs", [])
            
            # Use same length for all
            min_len = min(len(states), len(actions), len(rewards), len(old_probs))
            
            all_states.extend(states[:min_len])
            all_actions.extend(actions[:min_len])
            all_rewards.extend(rewards[:min_len])
            all_old_probs.extend(old_probs[:min_len])
        
        if not all_states:
            return {"error": "No valid training data"}
        
        # Train for multiple epochs
        training_metrics = []
        for epoch in range(epochs):
            metrics = policy_model.train_step(all_states, all_actions, all_rewards, all_old_probs)
            metrics["epoch"] = epoch + 1
            training_metrics.append(metrics)
        
        # Save model
        policy_model.save_model(self.model_save_path)
        
        return {
            "method": "Custom GRPO",
            "epochs": epochs,
            "total_samples": len(all_states),
            "metrics": training_metrics,
            "final_loss": training_metrics[-1].get("total_loss", 0.0) if training_metrics else 0.0
        }
    
    async def train_on_simulated_ehr(
        self,
        ehr_url: str,
        num_episodes: Optional[int] = None,
        epochs_per_batch: Optional[int] = None,
        max_steps_per_episode: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Train policy on simulated EHR environment.
        
        Args:
            ehr_url: URL of simulated EHR
            num_episodes: Number of episodes to collect (uses config if None)
            epochs_per_batch: Training epochs per batch (uses config if None)
            max_steps_per_episode: Maximum steps per episode (uses config if None)
            
        Returns:
            Training summary
        """
        # Load configuration
        try:
            from config.training_config import fine_tuning_config
            episode_config = fine_tuning_config.episode_config
        except ImportError:
            # Fallback defaults
            class DefaultConfig:
                num_episodes = 50
                epochs_per_batch = 5
                max_steps_per_episode = 100
                use_policy_after_episodes = 10
                exploration_rate = 0.5
            episode_config = DefaultConfig()
        
        # Use provided values or config defaults
        num_episodes = num_episodes or episode_config.num_episodes
        epochs_per_batch = epochs_per_batch or episode_config.epochs_per_batch
        max_steps_per_episode = max_steps_per_episode or episode_config.max_steps_per_episode
        use_policy_after = getattr(episode_config, 'use_policy_after_episodes', 10)
        exploration_rate = getattr(episode_config, 'exploration_rate', 0.5)
        
        print(f"Starting training on {num_episodes} episodes...")
        
        all_episodes = []
        
        # Collect episodes (alternate between exploration and exploitation)
        for i in range(num_episodes):
            # Generate random HPI for training
            hpi = self._generate_training_hpi(i)
            
            # Use policy based on exploration rate and episode count
            use_policy = (i > use_policy_after) and (i % int(1 / exploration_rate) == 0) if exploration_rate > 0 else (i > use_policy_after)
            
            episode = await self.collect_episode(
                ehr_url, 
                hpi, 
                use_policy=use_policy,
                max_steps=max_steps_per_episode
            )
            
            if "episode" in episode:
                all_episodes.append(episode)
            
            # Train periodically
            if (i + 1) % 10 == 0:
                print(f"Training on {len(all_episodes)} episodes...")
                train_result = await self.train_on_episodes(all_episodes, epochs=epochs_per_batch)
                print(f"Training loss: {train_result.get('final_loss', 0.0):.4f}")
        
        # Final training
        print("Final training...")
        final_result = await self.train_on_episodes(all_episodes, epochs=epochs_per_batch * 2)
        
        return {
            "total_episodes": num_episodes,
            "collected_episodes": len(all_episodes),
            "final_training": final_result
        }
    
    def _generate_training_hpi(self, episode_idx: int) -> HPI:
        """Generate random HPI for training."""
        from models.hpi_schema import HPI, HPIDetails, Medication
        
        # Generate variety of HPI data for training
        complaints = [
            "Chest pain", "Abdominal pain", "Headache", "Shortness of breath",
            "Fever", "Back pain", "Joint pain", "Dizziness"
        ]
        
        locations = [
            "Substernal", "Right lower quadrant", "Bilateral", "Frontal",
            "Lower back", "Left knee", "Central chest"
        ]
        
        severities = ["3/10", "5/10", "7/10", "8/10", "mild", "moderate", "severe"]
        
        hpi_details = HPIDetails(
            onset=f"{episode_idx % 7 + 1} days ago",
            location=locations[episode_idx % len(locations)],
            severity=severities[episode_idx % len(severities)],
            duration=f"{episode_idx % 5 + 1} hours",
            characteristics="Sharp" if episode_idx % 2 == 0 else "Dull"
        )
        
        return HPI(
            chief_complaint=complaints[episode_idx % len(complaints)],
            hpi=hpi_details,
            pmh=["HTN"] if episode_idx % 3 == 0 else [],
            medications=[
                Medication(name="Metformin", dosage="500mg", frequency="BD")
            ] if episode_idx % 2 == 0 else [],
            allergies=["Penicillin"] if episode_idx % 4 == 0 else []
        )
    
    def save_training_data(self, path: str):
        """Save collected training data."""
        with open(path, "w") as f:
            json.dump(self.training_data, f, indent=2)
    
    def load_training_data(self, path: str):
        """Load training data from file."""
        with open(path, "r") as f:
            self.training_data = json.load(f)


# Global trainer instance
trainer = PolicyTrainer()


