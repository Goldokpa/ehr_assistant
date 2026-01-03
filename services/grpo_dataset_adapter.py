"""Dataset adapter to convert episode data to TRL GRPO format with visual context."""
from typing import List, Dict, Any, Optional
import numpy as np

# Try to import datasets
try:
    from datasets import Dataset
    DATASETS_AVAILABLE = True
except ImportError:
    DATASETS_AVAILABLE = False
    Dataset = None
    print("Hugging Face Datasets not available. Install with: pip install datasets")

# Try to import vision encoder for visual descriptions
try:
    from transformers import CLIPProcessor, CLIPModel
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


class GRPODatasetAdapter:
    """Adapter to convert episode data to TRL GRPO dataset format with visual context."""
    
    def __init__(self, vision_model: Optional[str] = None, device: str = "cpu"):
        """
        Initialize dataset adapter.
        
        Args:
            vision_model: Optional CLIP model name for visual descriptions
            device: Device for vision model
        """
        if not DATASETS_AVAILABLE:
            raise ImportError("Hugging Face Datasets required. Install with: pip install datasets")
        
        self.vision_model = vision_model
        self.device = device
        self.clip_processor = None
        self.clip_model = None
        
        # Load CLIP for visual descriptions if available
        if vision_model and CLIP_AVAILABLE:
            try:
                self.clip_processor = CLIPProcessor.from_pretrained(vision_model)
                self.clip_model = CLIPModel.from_pretrained(vision_model).to(device)
                self.clip_model.eval()
                print(f"CLIP model loaded for visual descriptions: {vision_model}")
            except Exception as e:
                print(f"Could not load CLIP model for visual descriptions: {e}")
                self.clip_processor = None
                self.clip_model = None
    
    def episodes_to_dataset(
        self,
        episodes: List[Dict[str, Any]],
        state_to_prompt_fn: Optional[callable] = None
    ) -> Dataset:
        """
        Convert episode data to Hugging Face Dataset format for GRPO.
        
        GRPO expects a dataset with "prompt" field. Each prompt will be
        used to generate multiple completions, which are then ranked by rewards.
        
        Args:
            episodes: List of episode dictionaries with states, actions, rewards
            state_to_prompt_fn: Optional function to convert state dict to prompt string.
                              If None, uses default conversion.
        
        Returns:
            Hugging Face Dataset with "prompt" field
        """
        if not DATASETS_AVAILABLE:
            raise ImportError("Hugging Face Datasets required")
        
        prompts = []
        
        for episode_data in episodes:
            episode = episode_data.get("episode", {})
            states = episode.get("states", [])
            actions = episode.get("actions", [])
            rewards = episode.get("rewards", [])
            
            # Convert each state-action pair to a prompt
            for i, (state, action) in enumerate(zip(states, actions)):
                if state_to_prompt_fn:
                    prompt = state_to_prompt_fn(state, action)
                else:
                    # Check if state has MiniWoB++ observation
                    miniwob_obs = state.get("miniwob_observation")
                    if miniwob_obs:
                        prompt = self._miniwob_to_prompt(miniwob_obs, action)
                    else:
                        prompt = self._default_state_to_prompt(state, action)
                
                prompts.append({
                    "prompt": prompt,
                    "state": state,
                    "action": action,
                    "reward": rewards[i] if i < len(rewards) else 0.0,
                    "episode_id": episode_data.get("episode_id", 0)
                })
        
        # Create dataset
        dataset = Dataset.from_list(prompts)
        return dataset
    
    def _default_state_to_prompt(self, state: Dict[str, Any], action: Dict[str, Any]) -> str:
        """
        Default conversion of state+action to prompt string.
        
        Args:
            state: State dictionary
            action: Action dictionary
            
        Returns:
            Prompt string for the model
        """
        # Extract key information from state
        page_url = state.get("page_url", "")
        hpi_fields = state.get("hpi_fields", {})
        filled_fields = state.get("filled_fields", set())
        available_fields = state.get("available_fields", [])
        
        # Build prompt
        prompt_parts = [
            "You are an AI assistant helping to fill EHR forms.",
            f"Current page: {page_url}",
            "",
            "HPI Fields to fill:",
        ]
        
        # Add HPI fields
        for field, value in hpi_fields.items():
            if value:
                prompt_parts.append(f"- {field}: {value}")
            else:
                prompt_parts.append(f"- {field}: [TO FILL]")
        
        prompt_parts.append("")
        prompt_parts.append(f"Already filled fields: {', '.join(filled_fields) if filled_fields else 'None'}")
        prompt_parts.append(f"Available form fields: {', '.join(available_fields) if available_fields else 'None'}")
        prompt_parts.append("")
        prompt_parts.append("Select the next action to take. Respond in JSON format with:")
        prompt_parts.append("- action_type: Type of action (click, type, select, navigate)")
        prompt_parts.append("- field: Field name to interact with")
        prompt_parts.append("- value: Value to enter (if applicable)")
        prompt_parts.append("- reasoning: Brief explanation")
        
        return "\n".join(prompt_parts)
    
    def _miniwob_to_prompt(
        self,
        observation: Dict[str, Any],
        action: Dict[str, Any]
    ) -> str:
        """
        Convert MiniWoB++ observation to prompt with visual context.
        
        Args:
            observation: MiniWoB++ observation dict with:
                - screenshot: RGB image (H, W, 3) uint8
                - dom_elements: List of DOM element dicts
                - utterance: Task instruction string
                - fields: Extracted key-value pairs
            action: Action dictionary
            
        Returns:
            Prompt string with visual and DOM context
        """
        screenshot = observation.get("screenshot")
        dom_elements = observation.get("dom_elements", [])
        utterance = observation.get("utterance", "")
        fields = observation.get("fields", ())
        
        # Build visual description
        visual_desc = self._describe_visual_scene(screenshot)
        
        # Summarize DOM elements
        dom_summary = self._summarize_dom_elements(dom_elements)
        
        # Extract fields information
        fields_info = self._format_fields(fields)
        
        # Build comprehensive prompt
        prompt_parts = [
            "You are an AI assistant automating web form filling. Analyze the page and select the best action.",
            "",
            "=== Visual Context ===",
            visual_desc,
            "",
            "=== DOM Structure ===",
            dom_summary,
            "",
            "=== Task ===",
            utterance,
        ]
        
        if fields_info:
            prompt_parts.append("")
            prompt_parts.append("=== Fields to Fill ===")
            prompt_parts.append(fields_info)
        
        prompt_parts.append("")
        prompt_parts.append("=== Action Selection ===")
        prompt_parts.append("Select the next action in JSON format:")
        prompt_parts.append("{")
        prompt_parts.append('    "action_type": "click|type|select|navigate",')
        prompt_parts.append('    "field": "field_name",')
        prompt_parts.append('    "value": "value_to_enter",')
        prompt_parts.append('    "reasoning": "brief explanation"')
        prompt_parts.append("}")
        
        return "\n".join(prompt_parts)
    
    def _describe_visual_scene(self, screenshot: Optional[np.ndarray]) -> str:
        """
        Generate text description of visual scene from screenshot.
        
        Args:
            screenshot: RGB image array (H, W, 3) uint8 or None
            
        Returns:
            Text description of the visual scene
        """
        if screenshot is None:
            return "No screenshot available"
        
        # Option 1: Use CLIP to generate description (if available)
        if self.clip_model and self.clip_processor:
            try:
                # Use CLIP to find best matching text description
                descriptions = [
                    "A web form with input fields and buttons",
                    "A form page with text inputs and submit button",
                    "A webpage with multiple form elements",
                    "A form interface with labels and input boxes",
                    "A web page with interactive form elements"
                ]
                
                inputs = self.clip_processor(
                    images=screenshot,
                    text=descriptions,
                    return_tensors="pt",
                    padding=True
                ).to(self.device)
                
                import torch
                with torch.no_grad():
                    outputs = self.clip_model(**inputs)
                    # Get best matching description
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)
                    best_idx = probs.argmax().item()
                    return descriptions[best_idx]
            except Exception as e:
                # Fallback to simple description
                pass
        
        # Option 2: Simple description based on image properties
        try:
            if isinstance(screenshot, np.ndarray):
                h, w = screenshot.shape[:2]
                # Count non-white pixels (rough estimate of content)
                gray = np.mean(screenshot, axis=2) if len(screenshot.shape) == 3 else screenshot
                content_ratio = np.sum(gray < 240) / (h * w)
                
                if content_ratio > 0.3:
                    return f"Web page with visible content (resolution: {w}x{h})"
                else:
                    return f"Web page with minimal content (resolution: {w}x{h})"
        except Exception:
            pass
        
        # Fallback
        return "Web page screenshot available"
    
    def _summarize_dom_elements(self, dom_elements: List[Dict[str, Any]]) -> str:
        """
        Summarize DOM elements into text description.
        
        Args:
            dom_elements: List of DOM element dictionaries
            
        Returns:
            Text summary of DOM structure
        """
        if not dom_elements:
            return "No DOM elements available"
        
        # Count element types
        element_counts = {}
        interactive_elements = []
        
        for elem in dom_elements[:20]:  # Limit to first 20
            tag = elem.get("tag", "").lower()
            text = elem.get("text", "").strip()
            elem_id = elem.get("id", "")
            
            # Count by type
            if "input" in tag or "textarea" in tag or "select" in tag:
                element_counts["inputs"] = element_counts.get("inputs", 0) + 1
            elif "button" in tag:
                element_counts["buttons"] = element_counts.get("buttons", 0) + 1
            elif "a" in tag or "link" in tag:
                element_counts["links"] = element_counts.get("links", 0) + 1
            
            # Collect interactive elements with text
            if text and (tag in ["button", "input", "a", "select"] or elem_id):
                interactive_elements.append({
                    "type": tag,
                    "text": text[:50],  # Truncate long text
                    "id": elem_id
                })
        
        # Build summary
        summary_parts = []
        
        if element_counts:
            counts_str = ", ".join([f"{count} {elem_type}" for elem_type, count in element_counts.items()])
            summary_parts.append(f"Interactive elements: {counts_str}")
        
        if interactive_elements:
            summary_parts.append("")
            summary_parts.append("Key interactive elements:")
            for elem in interactive_elements[:10]:  # Limit to 10
                elem_desc = f"  - {elem['type']}"
                if elem['id']:
                    elem_desc += f" (id: {elem['id']})"
                if elem['text']:
                    elem_desc += f": {elem['text']}"
                summary_parts.append(elem_desc)
        
        if not summary_parts:
            return f"DOM structure with {len(dom_elements)} elements"
        
        return "\n".join(summary_parts)
    
    def _format_fields(self, fields: tuple) -> str:
        """
        Format extracted fields for prompt.
        
        Args:
            fields: Tuple of (key, value) pairs
            
        Returns:
            Formatted fields string
        """
        if not fields:
            return ""
        
        field_lines = []
        for key, value in fields:
            field_lines.append(f"  - {key}: {value}")
        
        return "\n".join(field_lines)
    
    def create_prompt_from_state(
        self,
        state: Dict[str, Any],
        include_actions: bool = False,
        candidate_actions: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        Create a prompt from state dictionary (for inference).
        
        Args:
            state: State dictionary
            include_actions: Whether to include candidate actions in prompt
            candidate_actions: List of candidate actions if include_actions is True
            
        Returns:
            Prompt string
        """
        # Check if state has MiniWoB++ observation
        miniwob_obs = state.get("miniwob_observation")
        if miniwob_obs:
            return self._miniwob_to_prompt(miniwob_obs, {})
        else:
            return self._default_state_to_prompt(state, {})

