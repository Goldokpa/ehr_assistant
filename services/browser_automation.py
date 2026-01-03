"""Browser automation service using Playwright."""
import io
import logging
from typing import Any, Dict, Optional, Set

import numpy as np
from PIL import Image
from playwright.async_api import Browser, BrowserContext, Page, async_playwright

from adapters.base_adapter import BaseEHRAdapter
from adapters.cerner_adapter import CernerAdapter
from adapters.emis_adapter import EMISAdapter
from adapters.epic_adapter import EpicAdapter
from config.settings import settings
from models.hpi_schema import HPI
from models.policy_model import get_policy_model
from services.reward_calculator import RewardCalculator
from services.state_extractor import StateExtractor
from utils.logging import audit_logger

logger = logging.getLogger(__name__)


class BrowserAutomationService:
    """Service for browser automation and EHR form filling."""

    def __init__(self) -> None:
        """Initialize browser automation service."""
        self.playwright = None
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.current_adapter: Optional[BaseEHRAdapter] = None
        self.is_paused = False
        self._last_episode: Optional[Dict[str, Any]] = None
        self._initialized = False

    async def _ensure_playwright(self) -> None:
        """Ensure Playwright is initialized (lazy initialization)."""
        if not self._initialized:
            self.playwright = await async_playwright().start()
            self._initialized = True
    
    async def launch_browser(self, headless: Optional[bool] = None) -> None:
        """Launch browser instance."""
        await self._ensure_playwright()

        if self.browser:
            return

        headless_mode = headless if headless is not None else settings.browser_headless

        self.browser = await self.playwright.chromium.launch(headless=headless_mode)
        self.context = await self.browser.new_context()
        self.page = await self.context.new_page()
        logger.info("Browser launched in %s mode", "headless" if headless_mode else "headed")
    
    async def navigate_to_ehr(self, url: str) -> Dict[str, Any]:
        """
        Navigate to EHR URL and detect EHR system.
        
        Args:
            url: EHR URL
            
        Returns:
            Dictionary with detection results
        """
        if not self.page:
            await self.launch_browser()
        
        await self.page.goto(url, wait_until="networkidle", timeout=settings.browser_timeout)
        
        # Auto-detect EHR if enabled
        if settings.ehr_auto_detect:
            adapter = await self._detect_ehr()
            if adapter:
                self.current_adapter = adapter
                return {
                    "success": True,
                    "ehr_detected": adapter.get_ehr_name(),
                    "adapter": adapter
                }
        
        # Use configured adapter
        adapter_name = settings.default_ehr_adapter
        if adapter_name == "auto":
            adapter = await self._detect_ehr()
        else:
            adapter = self._get_adapter_by_name(adapter_name)
        
        if adapter:
            self.current_adapter = adapter
            return {
                "success": True,
                "ehr_detected": adapter.get_ehr_name(),
                "adapter": adapter
            }
        
        return {
            "success": False,
            "error": "Could not detect or load EHR adapter"
        }
    
    async def _detect_ehr(self) -> Optional[BaseEHRAdapter]:
        """Auto-detect EHR system from current page."""
        if not self.page or not self.context:
            return None
        
        adapters = [
            EpicAdapter(self.page, self.context),
            CernerAdapter(self.page, self.context),
            EMISAdapter(self.page, self.context),
        ]
        
        for adapter in adapters:
            try:
                if await adapter.detect_ehr():
                    return adapter
            except Exception:
                continue
        
        return None
    
    def _get_adapter_by_name(self, name: str) -> Optional[BaseEHRAdapter]:
        """Get adapter by name."""
        if not self.page or not self.context:
            return None
        
        adapters = {
            "epic": EpicAdapter,
            "cerner": CernerAdapter,
            "emis": EMISAdapter,
        }
        
        adapter_class = adapters.get(name.lower())
        if adapter_class:
            return adapter_class(self.page, self.context)
        
        return None
    
    async def fill_hpi(self, hpi: HPI, session_id: str, use_policy: bool = True) -> Dict[str, Any]:
        """
        Fill HPI structure in EHR using policy model or direct adapter.
        
        Args:
            hpi: HPI structure
            session_id: Session ID for logging
            use_policy: Whether to use policy model for action selection
            
        Returns:
            Dictionary with fill results
        """
        if not self.current_adapter:
            return {
                "success": False,
                "error": "No EHR adapter loaded"
            }
        
        if self.is_paused:
            return {
                "success": False,
                "error": "Automation is paused"
            }
        
        if use_policy and settings.use_policy_model:
            return await self._fill_hpi_with_policy(hpi, session_id)
        else:
            return await self._fill_hpi_direct(hpi, session_id)
    
    async def _fill_hpi_direct(self, hpi: HPI, session_id: str) -> Dict[str, Any]:
        """Fill HPI using direct adapter method (original implementation)."""
        try:
            results = await self.current_adapter.fill_hpi(hpi)
            
            # Log browser actions
            for field_path, result in results.items():
                audit_logger.log_browser_action(
                    session_id=session_id,
                    action_type="fill_field",
                    target_element=field_path,
                    success=result.get("success", False),
                    error=result.get("error"),
                    explainability=result.get("explainability")
                )
            
            # Check overall success
            all_success = all(r.get("success", False) for r in results.values())
            
            return {
                "success": all_success,
                "results": results,
                "adapter": self.current_adapter.get_ehr_name()
            }
            
        except Exception as e:
            audit_logger.log_error(
                session_id=session_id,
                error_type="browser_automation_error",
                error_message=str(e)
            )
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _fill_hpi_with_policy(self, hpi: HPI, session_id: str) -> Dict[str, Any]:
        """
        Fill HPI using Liquid AI style direct action generation.
        
        Follows Liquid AI browser control pattern:
        - Direct action generation (no candidate actions)
        - LLM generates action from observation
        - Simpler, more direct control loop
        """
        filled_fields = set()
        episode_actions = []
        episode_results = []
        episode_states = []
        policy_model = get_policy_model()
        
        try:
            max_steps = 50  # Prevent infinite loops
            step = 0
            
            while step < max_steps:
                # Extract current state
                state = await StateExtractor.extract_state(
                    self.page, self.current_adapter, hpi, filled_fields
                )
                episode_states.append(state)
                
                # Check if all fields are filled
                if not state.get("hpi_fields"):
                    break
                
                # Convert state to MiniWoB++ observation format
                miniwob_obs = self._state_to_miniwob_observation(state)
                
                # Liquid AI pattern: Direct action generation (no candidate actions)
                action_result = policy_model.generate_action(miniwob_obs)
                action_dict = action_result
                
                # Check if we should stop
                if action_dict.get("action") == "wait":
                    break
                
                # Map Liquid AI action format to our adapter format
                mapped_action = self._map_liquid_ai_action_to_adapter(
                    action_dict, state, hpi, filled_fields
                )
                
                if not mapped_action:
                    step += 1
                    continue
                
                episode_actions.append(mapped_action)
                
                # Execute action based on type
                result = await self._execute_liquid_ai_action(
                    action_dict, mapped_action, hpi, filled_fields
                )
                
                if result.get("success") and mapped_action.get("field_path"):
                    filled_fields.add(mapped_action["field_path"])
                
                episode_results.append(result)
                
                # Log action
                audit_logger.log_browser_action(
                    session_id=session_id,
                    action_type=action_dict.get("action", "unknown"),
                    target_element=action_dict.get("target", ""),
                    success=result.get("success", False),
                    error=result.get("error"),
                    explainability={
                        **action_result,
                        **result.get("explainability", {})
                    }
                )
                
                step += 1
            
            # Calculate rewards for training
            rewards = []
            for i, (action, result) in enumerate(zip(episode_actions, episode_results)):
                prev_state = episode_states[i] if i > 0 else None
                curr_state = episode_states[i + 1] if i + 1 < len(episode_states) else state
                reward = RewardCalculator.calculate_reward(action, result, curr_state, prev_state)
                rewards.append(reward)
            
            # Store episode data for training
            self._last_episode = {
                "states": episode_states,
                "actions": episode_actions,
                "rewards": rewards,
                "results": episode_results
            }
            
            # Check overall success
            final_state = await StateExtractor.extract_state(
                self.page, self.current_adapter, hpi, filled_fields
            )
            all_filled = len(final_state.get("hpi_fields", {})) == 0
            
            # Build results dictionary
            results_dict = {}
            for action, result in zip(episode_actions, episode_results):
                field_path = action.get("field_path") or action.get("target", "")
                if field_path:
                    results_dict[field_path] = result
            
            return {
                "success": all_filled,
                "results": results_dict,
                "adapter": self.current_adapter.get_ehr_name(),
                "steps": step,
                "policy_used": True,
                "method": "Liquid AI direct generation"
            }
            
        except Exception as e:
            audit_logger.log_error(
                session_id=session_id,
                error_type="browser_automation_error",
                error_message=str(e)
            )
            return {
                "success": False,
                "error": str(e)
            }
    
    async def pause(self):
        """Pause automation."""
        self.is_paused = True
    
    async def resume(self):
        """Resume automation."""
        self.is_paused = False
    
    async def get_policy_debug_info(self) -> Dict[str, Any]:
        """
        Get policy debug information.
        
        Returns:
            Dictionary with policy decisions and explainability
        """
        if not self.current_adapter:
            return {
                "error": "No adapter loaded"
            }
        
        # Extract current state if page is available
        if self.page and self.current_adapter:
            # Create dummy HPI for state extraction
            from models.hpi_schema import HPI
            dummy_hpi = HPI(chief_complaint="")
            state = await StateExtractor.extract_state(
                self.page, self.current_adapter, dummy_hpi, set()
            )
            candidate_actions = StateExtractor.generate_actions(state, self.current_adapter)
            
            # Use Liquid AI direct action generation
            policy_model = get_policy_model()
            miniwob_obs = self._state_to_miniwob_observation(state)
            action_result = policy_model.generate_action(miniwob_obs)
            
            return {
                "ehr_adapter": self.current_adapter.get_ehr_name(),
                "available_fields": state.get("available_fields", []),
                "policy_confidence": action_result.get("confidence", 0.0),
                "next_action": {
                    "action": action_result.get("action"),
                    "target": action_result.get("target"),
                    "value": action_result.get("value"),
                    "reasoning": action_result.get("reasoning")
                },
                "model": action_result.get("model", "Liquid AI LFM2"),
                "reasoning": action_result.get("reasoning", "")
            }
        
        # Fallback
        selectors = self.current_adapter.get_field_selectors() if self.current_adapter else {}
        return {
            "ehr_adapter": self.current_adapter.get_ehr_name() if self.current_adapter else "unknown",
            "available_fields": list(selectors.keys()),
            "policy_confidence": 0.0,
            "next_action": None,
            "candidate_actions": [],
            "error": "No page or adapter loaded"
        }
    
    def _map_liquid_ai_action_to_adapter(
        self,
        action_dict: Dict[str, Any],
        state: Dict[str, Any],
        hpi: HPI,
        filled_fields: set
    ) -> Optional[Dict[str, Any]]:
        """
        Map Liquid AI action format to adapter action format.
        
        Args:
            action_dict: Liquid AI action dict with action, target, value
            state: Current state
            hpi: HPI data
            filled_fields: Already filled fields
            
        Returns:
            Adapter action dict or None if invalid
        """
        action_type = action_dict.get("action", "").lower()
        target = action_dict.get("target", "")
        value = action_dict.get("value", "")
        
        # Map action types
        if action_type == "type":
            # Find field path from target
            field_path = self._find_field_path_from_target(target, state, hpi, filled_fields)
            if field_path:
                return {
                    "type": "TYPE",
                    "field_path": field_path,
                    "selector": target,  # Use target as selector
                    "value": value
                }
        elif action_type == "click":
            # Click action - map to field if applicable
            field_path = self._find_field_path_from_target(target, state, hpi, filled_fields)
            return {
                "type": "CLICK",
                "field_path": field_path or "",
                "selector": target,
                "value": ""
            }
        elif action_type == "select":
            field_path = self._find_field_path_from_target(target, state, hpi, filled_fields)
            if field_path:
                return {
                    "type": "SELECT",
                    "field_path": field_path,
                    "selector": target,
                    "value": value
                }
        
        return None
    
    def _find_field_path_from_target(
        self,
        target: str,
        state: Dict[str, Any],
        hpi: HPI,
        filled_fields: set
    ) -> Optional[str]:
        """Find field path from target (id, selector, or field name)."""
        if not target:
            return None
        
        # Check if target is a field name directly
        hpi_fields = state.get("hpi_fields", {})
        if target in hpi_fields and target not in filled_fields:
            return target
        
        # Check available fields
        available_fields = state.get("available_fields", [])
        for field_path in available_fields:
            if target.lower() in field_path.lower() or field_path.lower() in target.lower():
                if field_path not in filled_fields:
                    return field_path
        
        # Try to match by HPI field names
        for field_path, field_value in hpi_fields.items():
            if target.lower() in field_path.lower():
                if field_path not in filled_fields:
                    return field_path
        
        return None
    
    async def _execute_liquid_ai_action(
        self,
        action_dict: Dict[str, Any],
        mapped_action: Dict[str, Any],
        hpi: HPI,
        filled_fields: set
    ) -> Dict[str, Any]:
        """
        Execute Liquid AI generated action.
        
        Args:
            action_dict: Liquid AI action dict
            mapped_action: Mapped adapter action dict
            hpi: HPI data
            filled_fields: Already filled fields
            
        Returns:
            Result dictionary
        """
        action_type = action_dict.get("action", "").lower()
        
        try:
            if action_type == "type" and mapped_action.get("field_path"):
                # Type action - fill field
                result = await self.current_adapter.fill_field(
                    mapped_action["field_path"],
                    mapped_action["value"]
                )
                return result
                
            elif action_type == "click":
                # Click action - try to click element
                target = action_dict.get("target", "")
                if target:
                    try:
                        # Try to click by selector
                        await self.page.click(target, timeout=5000)
                        return {
                            "success": True,
                            "action": "click",
                            "target": target
                        }
                    except Exception as e:
                        return {
                            "success": False,
                            "action": "click",
                            "target": target,
                            "error": str(e)
                        }
                
            elif action_type == "select" and mapped_action.get("field_path"):
                # Select action
                result = await self.current_adapter.fill_field(
                    mapped_action["field_path"],
                    mapped_action["value"]
                )
                return result
                
            elif action_type == "navigate":
                # Navigate action
                target = action_dict.get("target", "")
                if target:
                    try:
                        await self.page.goto(target, timeout=30000)
                        return {
                            "success": True,
                            "action": "navigate",
                            "target": target
                        }
                    except Exception as e:
                        return {
                            "success": False,
                            "action": "navigate",
                            "target": target,
                            "error": str(e)
                        }
            
            # Unknown action type
            return {
                "success": False,
                "action": action_type,
                "error": f"Unknown action type: {action_type}"
            }
            
        except Exception as e:
            return {
                "success": False,
                "action": action_type,
                "error": str(e)
            }
    
    def _state_to_miniwob_observation(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert state dictionary to MiniWoB++ observation format.

        Args:
            state: State dictionary from StateExtractor

        Returns:
            MiniWoB++ observation dict with screenshot, dom_elements, utterance, fields
        """
        obs: Dict[str, Any] = {
            "screenshot": None,
            "dom_elements": [],
            "utterance": "",
            "fields": ()
        }
        
        # Take screenshot if page is available
        if self.page:
            try:
                screenshot_bytes = self.page.screenshot()
                if screenshot_bytes:
                    # Convert to numpy array
                    img = Image.open(io.BytesIO(screenshot_bytes))
                    img_rgb = img.convert("RGB")
                    obs["screenshot"] = np.array(img_rgb, dtype=np.uint8)
            except Exception as e:
                logger.warning("Error taking screenshot: %s", e)
        
        # Extract DOM elements (simplified - would need proper parsing)
        dom_features = state.get("dom_features", {})
        if dom_features:
            # Create simplified DOM elements from available fields
            available_fields = state.get("available_fields", [])
            for i, field_path in enumerate(available_fields[:20]):  # Limit to 20
                obs["dom_elements"].append({
                    "ref": i + 1,
                    "parent": 0,
                    "left": np.array([0.0], dtype=np.float32),
                    "top": np.array([0.0], dtype=np.float32),
                    "width": np.array([100.0], dtype=np.float32),
                    "height": np.array([20.0], dtype=np.float32),
                    "tag": "input_text",
                    "text": field_path.replace("_", " ").title(),
                    "value": "",
                    "id": field_path,
                    "classes": "form-field",
                    "bg_color": np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                    "fg_color": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
                    "flags": np.array([0, 0, 0, 1], dtype=np.int8)  # is_leaf = 1
                })
        
        # Build utterance from HPI fields
        hpi_fields = state.get("hpi_fields", {})
        if hpi_fields:
            utterance_parts = ["Fill the following EHR fields:"]
            for field_path, value in hpi_fields.items():
                utterance_parts.append(f"  - {field_path}: {value}")
            obs["utterance"] = "\n".join(utterance_parts)
        else:
            obs["utterance"] = "Fill out the EHR form"
        
        # Extract fields
        fields = []
        for field_path, value in hpi_fields.items():
            fields.append((field_path, str(value)))
        obs["fields"] = tuple(fields)
        
        return obs
    
    async def close(self) -> None:
        """Close browser and cleanup."""
        if self.browser:
            await self.browser.close()
            self.browser = None
            self.context = None
            self.page = None
            self.current_adapter = None
            logger.info("Browser closed")

        if self.playwright:
            await self.playwright.stop()
            self.playwright = None
            self._initialized = False


# Global browser automation service instance
browser_automation_service = BrowserAutomationService()

