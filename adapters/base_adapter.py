"""Abstract base adapter for EHR systems."""
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from playwright.async_api import BrowserContext, Page

from models.hpi_schema import HPI


class BaseEHRAdapter(ABC):
    """Abstract base class for EHR adapters."""
    
    def __init__(self, page: Page, context: BrowserContext) -> None:
        """
        Initialize EHR adapter.

        Args:
            page: Playwright page object
            context: Playwright browser context
        """
        self.page = page
        self.context = context
        self.ehr_name = self.get_ehr_name()
    
    @abstractmethod
    def get_ehr_name(self) -> str:
        """Return EHR system name."""
        pass
    
    @abstractmethod
    def detect_ehr(self) -> bool:
        """
        Detect if current page is this EHR system.
        
        Returns:
            True if this EHR is detected
        """
        pass
    
    @abstractmethod
    def get_field_selectors(self) -> Dict[str, str]:
        """
        Get CSS selectors for HPI fields.
        
        Returns:
            Dictionary mapping field paths to CSS selectors
        """
        pass
    
    @abstractmethod
    async def fill_field(self, field_path: str, value: Any) -> Dict[str, Any]:
        """
        Fill a single HPI field in the EHR.
        
        Args:
            field_path: Dot-separated field path (e.g., "hpi.severity")
            value: Value to fill
            
        Returns:
            Dictionary with success status and metadata
        """
        pass
    
    @abstractmethod
    async def fill_hpi(self, hpi: HPI) -> Dict[str, Any]:
        """
        Fill complete HPI structure in EHR.
        
        Args:
            hpi: HPI structure to fill
            
        Returns:
            Dictionary with results for each field
        """
        pass
    
    async def verify_field_filled(self, field_path: str, expected_value: Any) -> bool:
        """
        Verify that a field was filled correctly.
        
        Args:
            field_path: Field path
            expected_value: Expected value
            
        Returns:
            True if field matches expected value
        """
        try:
            selectors = self.get_field_selectors()
            selector = selectors.get(field_path)
            
            if not selector:
                return False
            
            element = await self.page.query_selector(selector)
            if not element:
                return False
            
            # Get current value
            tag_name = await element.evaluate("el => el.tagName.toLowerCase()")
            
            if tag_name == "input" or tag_name == "textarea":
                current_value = await element.input_value()
            else:
                current_value = await element.text_content()
            
            return str(current_value).strip() == str(expected_value).strip()
            
        except Exception:
            return False
    
    async def safe_fill_field(self, field_path: str, value: Any, safe_mode: bool = True) -> Dict[str, Any]:
        """
        Safely fill field with overwrite protection.
        
        Args:
            field_path: Field path
            value: Value to fill
            safe_mode: If True, check for existing value before overwriting
            
        Returns:
            Dictionary with result
        """
        try:
            # Check if field already has value (safe mode)
            if safe_mode:
                existing_value = await self._get_field_value(field_path)
                if existing_value and existing_value.strip():
                    return {
                        "success": False,
                        "error": "Field already has value and safe mode is enabled",
                        "existing_value": existing_value
                    }
            
            # Fill the field
            result = await self.fill_field(field_path, value)
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _get_field_value(self, field_path: str) -> Optional[str]:
        """Get current value of a field."""
        try:
            selectors = self.get_field_selectors()
            selector = selectors.get(field_path)
            
            if not selector:
                return None
            
            element = await self.page.query_selector(selector)
            if not element:
                return None
            
            tag_name = await element.evaluate("el => el.tagName.toLowerCase()")
            
            if tag_name == "input" or tag_name == "textarea":
                return await element.input_value()
            else:
                return await element.text_content()
                
        except Exception:
                return None



