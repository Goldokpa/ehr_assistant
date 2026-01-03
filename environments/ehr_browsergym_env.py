"""BrowserGym environment wrapper for EHR form filling tasks."""
import gymnasium as gym
from typing import Dict, Any, Optional, List, Tuple
import numpy as np

try:
    import browsergym.core  # Registers the open-ended task as a gym environment
    BROWSERGYM_AVAILABLE = True
except ImportError:
    BROWSERGYM_AVAILABLE = False
    print("BrowserGym not available. Install with: pip install browsergym")

try:
    from openenv import OpenEnv
    OPENENV_AVAILABLE = True
except ImportError:
    OPENENV_AVAILABLE = False
    print("OpenEnv not available. Install with: pip install openenv")


class EHREnvironment(OpenEnv):
    """BrowserGym-based environment for EHR form filling using OpenEnv interface."""
    
    def __init__(
        self,
        ehr_url: str,
        hpi_data: Optional[Dict[str, Any]] = None,
        headless: bool = True,
        wait_for_user_message: bool = False
    ):
        """
        Initialize EHR BrowserGym environment.
        
        Args:
            ehr_url: URL of EHR form page
            hpi_data: HPI data dictionary to fill (optional, can be set via reset)
            headless: Whether to run browser in headless mode
            wait_for_user_message: Whether to wait for user message in BrowserGym
        """
        if not BROWSERGYM_AVAILABLE:
            raise ImportError("BrowserGym not installed. Install with: pip install browsergym")
        if not OPENENV_AVAILABLE:
            raise ImportError("OpenEnv not installed. Install with: pip install openenv")
        
        super().__init__()
        
        self.ehr_url = ehr_url
        self.hpi_data = hpi_data or {}
        self.headless = headless
        self.wait_for_user_message = wait_for_user_message
        
        # Create BrowserGym environment
        self.env = gym.make(
            "browsergym/openended",
            task_kwargs={
                "start_url": ehr_url,
                "goal": self._build_goal_message(),
            },
            wait_for_user_message=wait_for_user_message,
            headless=headless,
        )
        
        self.observation = None
        self.info = None
        self.current_step = 0
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
    
    def _build_goal_message(self) -> str:
        """Build goal message from HPI data."""
        if not self.hpi_data:
            return "Fill out the EHR patient note form with the provided information."
        
        goal_parts = ["Fill out the EHR form with the following patient information:"]
        
        if self.hpi_data.get("chief_complaint"):
            goal_parts.append(f"Chief Complaint: {self.hpi_data['chief_complaint']}")
        
        hpi = self.hpi_data.get("hpi", {})
        if hpi:
            goal_parts.append("\nHistory of Present Illness:")
            if hpi.get("onset"):
                goal_parts.append(f"  - Onset: {hpi['onset']}")
            if hpi.get("location"):
                goal_parts.append(f"  - Location: {hpi['location']}")
            if hpi.get("duration"):
                goal_parts.append(f"  - Duration: {hpi['duration']}")
            if hpi.get("severity"):
                goal_parts.append(f"  - Severity: {hpi['severity']}")
            if hpi.get("characteristics"):
                goal_parts.append(f"  - Characteristics: {hpi['characteristics']}")
            if hpi.get("radiation"):
                goal_parts.append(f"  - Radiation: {hpi['radiation']}")
            if hpi.get("aggravating_factors"):
                goal_parts.append(f"  - Aggravating Factors: {hpi['aggravating_factors']}")
            if hpi.get("relieving_factors"):
                goal_parts.append(f"  - Relieving Factors: {hpi['relieving_factors']}")
            if hpi.get("timing"):
                goal_parts.append(f"  - Timing: {hpi['timing']}")
            if hpi.get("associated_symptoms"):
                goal_parts.append(f"  - Associated Symptoms: {hpi['associated_symptoms']}")
        
        if self.hpi_data.get("pmh"):
            goal_parts.append(f"\nPast Medical History: {', '.join(self.hpi_data['pmh'])}")
        
        if self.hpi_data.get("medications"):
            meds = self.hpi_data["medications"]
            if isinstance(meds, list):
                med_text = "; ".join([
                    f"{m.get('name', '')} {m.get('dosage', '')} {m.get('frequency', '')}".strip()
                    for m in meds
                ])
                goal_parts.append(f"\nMedications: {med_text}")
        
        if self.hpi_data.get("allergies"):
            goal_parts.append(f"\nAllergies: {', '.join(self.hpi_data['allergies'])}")
        
        return "\n".join(goal_parts)
    
    def reset(self, hpi_data: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Reset environment for new episode.
        
        Args:
            hpi_data: Optional HPI data to set goal for this episode
            
        Returns:
            Tuple of (observation, info)
        """
        # Update HPI data if provided
        if hpi_data:
            self.hpi_data = hpi_data
            # Recreate environment with new goal
            self.env = gym.make(
                "browsergym/openended",
                task_kwargs={
                    "start_url": self.ehr_url,
                    "goal": self._build_goal_message(),
                },
                wait_for_user_message=self.wait_for_user_message,
                headless=self.headless,
            )
        
        # Reset BrowserGym environment
        self.observation, self.info = self.env.reset()
        
        # Reset episode tracking
        self.current_step = 0
        self.episode_states = []
        self.episode_actions = []
        self.episode_rewards = []
        
        return self.observation, self.info
    
    def step(self, action: Any) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """
        Execute action in environment.
        
        Args:
            action: Action to execute (BrowserGym action format)
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Execute action in BrowserGym
        self.observation, reward, terminated, truncated, info = self.env.step(action)
        
        # Track episode data
        self.current_step += 1
        self.episode_states.append(self._extract_state())
        self.episode_actions.append(action)
        self.episode_rewards.append(reward)
        
        return self.observation, reward, terminated, truncated, info
    
    def state(self) -> Dict[str, Any]:
        """
        Get current state representation.
        
        Returns:
            State dictionary
        """
        return self._extract_state()
    
    def _extract_state(self) -> Dict[str, Any]:
        """Extract state from BrowserGym observation in MiniWoB++ format."""
        # Base state
        state = {
            "observation": self.observation,
            "step": self.current_step,
            "url": self.ehr_url,
            "hpi_data": self.hpi_data.copy() if self.hpi_data else {},
        }
        
        # Extract MiniWoB++-style observation
        miniwob_obs = self._extract_miniwob_observation()
        state["miniwob_observation"] = miniwob_obs
        
        # Legacy format for backward compatibility
        if isinstance(self.observation, dict):
            if "html" in self.observation:
                state["html"] = self.observation["html"]
            if "accessibility_tree" in self.observation:
                state["accessibility_tree"] = self.observation["accessibility_tree"]
            if "url" in self.observation:
                state["url"] = self.observation["url"]
        
        return state
    
    def _extract_miniwob_observation(self) -> Dict[str, Any]:
        """
        Extract MiniWoB++-style observation from BrowserGym observation.
        
        Returns:
            Dictionary with:
                - screenshot: RGB image (H, W, 3) uint8
                - dom_elements: List of DOM element dicts
                - utterance: Task instruction string
                - fields: Extracted key-value pairs
        """
        obs = {
            "screenshot": None,
            "dom_elements": [],
            "utterance": self._build_goal_message(),
            "fields": ()
        }
        
        if not isinstance(self.observation, dict):
            return obs
        
        # Extract screenshot if available
        if "screenshot" in self.observation:
            screenshot = self.observation["screenshot"]
            if isinstance(screenshot, np.ndarray):
                # Ensure it's RGB uint8
                if screenshot.dtype != np.uint8:
                    screenshot = (screenshot * 255).astype(np.uint8)
                obs["screenshot"] = screenshot
        elif "image" in self.observation:
            # Alternative key
            screenshot = self.observation["image"]
            if isinstance(screenshot, np.ndarray):
                if screenshot.dtype != np.uint8:
                    screenshot = (screenshot * 255).astype(np.uint8)
                obs["screenshot"] = screenshot
        
        # Extract DOM elements from accessibility tree or HTML
        if "accessibility_tree" in self.observation:
            obs["dom_elements"] = self._parse_accessibility_tree(
                self.observation["accessibility_tree"]
            )
        elif "dom_elements" in self.observation:
            obs["dom_elements"] = self.observation["dom_elements"]
        elif "html" in self.observation:
            # Try to parse HTML into DOM elements (simplified)
            obs["dom_elements"] = self._parse_html_simple(
                self.observation["html"]
            )
        
        # Extract fields from utterance (simplified)
        obs["fields"] = self._extract_fields_from_utterance(obs["utterance"])
        
        return obs
    
    def _parse_accessibility_tree(self, tree: Any) -> List[Dict[str, Any]]:
        """Parse accessibility tree into MiniWoB++ DOM element format."""
        elements = []
        
        def traverse(node, parent_ref=0, ref_counter=[1]):
            """Recursively traverse accessibility tree."""
            if not isinstance(node, dict):
                return
            
            # Create element dict
            elem = {
                "ref": ref_counter[0],
                "parent": parent_ref,
                "left": np.array([float(node.get("x", 0))], dtype=np.float32),
                "top": np.array([float(node.get("y", 0))], dtype=np.float32),
                "width": np.array([float(node.get("width", 0))], dtype=np.float32),
                "height": np.array([float(node.get("height", 0))], dtype=np.float32),
                "tag": node.get("role", "unknown").lower(),
                "text": node.get("name", "") or "",
                "value": node.get("value", ""),
                "id": node.get("id", ""),
                "classes": " ".join(node.get("classes", [])),
                "bg_color": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                "fg_color": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                "flags": np.array([0, 0, 0, 0], dtype=np.int8)
            }
            
            # Set focused flag if applicable
            if node.get("focused", False):
                elem["flags"][0] = 1
            
            elements.append(elem)
            current_ref = ref_counter[0]
            ref_counter[0] += 1
            
            # Traverse children
            children = node.get("children", [])
            for child in children:
                traverse(child, current_ref, ref_counter)
        
        if isinstance(tree, dict):
            traverse(tree)
        elif isinstance(tree, list):
            for node in tree:
                traverse(node)
        
        return elements
    
    def _parse_html_simple(self, html: str) -> List[Dict[str, Any]]:
        """Simple HTML parsing (fallback)."""
        # This is a simplified parser - in production, use proper HTML parser
        elements = []
        # For now, return empty list - proper parsing would require BeautifulSoup or similar
        return elements
    
    def _extract_fields_from_utterance(self, utterance: str) -> Tuple[Tuple[str, str], ...]:
        """Extract key-value pairs from utterance (simplified)."""
        fields = []
        
        # Extract HPI fields from utterance
        hpi = self.hpi_data.get("hpi", {})
        for key, value in hpi.items():
            if value:
                fields.append((key, str(value)))
        
        # Extract other fields
        if self.hpi_data.get("chief_complaint"):
            fields.append(("chief_complaint", self.hpi_data["chief_complaint"]))
        
        return tuple(fields)
    
    def get_episode_data(self) -> Dict[str, Any]:
        """
        Get complete episode data for training.
        
        Returns:
            Dictionary with states, actions, rewards
        """
        return {
            "states": self.episode_states,
            "actions": self.episode_actions,
            "rewards": self.episode_rewards,
            "total_reward": sum(self.episode_rewards),
            "steps": self.current_step,
        }
    
    def close(self):
        """Close environment."""
        if hasattr(self, 'env'):
            self.env.close()


def create_ehr_env(
    ehr_url: str,
    hpi_data: Optional[Dict[str, Any]] = None,
    headless: bool = True
) -> EHREnvironment:
    """
    Factory function to create EHR BrowserGym environment.
    
    Args:
        ehr_url: URL of EHR form page
        hpi_data: HPI data dictionary
        headless: Whether to run browser in headless mode
        
    Returns:
        EHREnvironment instance
    """
    return EHREnvironment(ehr_url=ehr_url, hpi_data=hpi_data, headless=headless)




