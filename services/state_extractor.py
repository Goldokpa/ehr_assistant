"""State extraction utilities for browser automation policy."""
from typing import Dict, List, Any, Set, Optional
from playwright.async_api import Page

from models.hpi_schema import HPI
from adapters.base_adapter import BaseEHRAdapter


class StateExtractor:
    """Extract state representation from browser page for policy model."""
    
    @staticmethod
    async def extract_state(
        page: Page,
        adapter: Optional[BaseEHRAdapter],
        hpi: HPI,
        filled_fields: Set[str]
    ) -> Dict[str, Any]:
        """
        Extract current browser/EHR state.
        
        Args:
            page: Playwright page object
            adapter: Current EHR adapter
            hpi: HPI structure to fill
            filled_fields: Set of already filled field paths
            
        Returns:
            State dictionary
        """
        state = {
            "page_url": page.url,
            "filled_fields": filled_fields,
            "hpi_fields": {},
            "available_fields": [],
            "dom_features": {}
        }
        
        # Extract HPI fields that need to be filled
        if adapter:
            selectors = adapter.get_field_selectors()
            state["available_fields"] = list(selectors.keys())
            
            # Map HPI fields to field paths
            hpi_fields_to_fill = {}
            
            # Chief complaint
            if hpi.chief_complaint and "chief_complaint" not in filled_fields:
                hpi_fields_to_fill["chief_complaint"] = hpi.chief_complaint
            
            # HPI details
            if hpi.hpi.onset and "hpi.onset" not in filled_fields:
                hpi_fields_to_fill["hpi.onset"] = hpi.hpi.onset
            if hpi.hpi.location and "hpi.location" not in filled_fields:
                hpi_fields_to_fill["hpi.location"] = hpi.hpi.location
            if hpi.hpi.duration and "hpi.duration" not in filled_fields:
                hpi_fields_to_fill["hpi.duration"] = hpi.hpi.duration
            if hpi.hpi.severity and "hpi.severity" not in filled_fields:
                hpi_fields_to_fill["hpi.severity"] = hpi.hpi.severity
            if hpi.hpi.characteristics and "hpi.characteristics" not in filled_fields:
                hpi_fields_to_fill["hpi.characteristics"] = hpi.hpi.characteristics
            if hpi.hpi.radiation and "hpi.radiation" not in filled_fields:
                hpi_fields_to_fill["hpi.radiation"] = hpi.hpi.radiation
            if hpi.hpi.aggravating_factors and "hpi.aggravating_factors" not in filled_fields:
                hpi_fields_to_fill["hpi.aggravating_factors"] = ", ".join(hpi.hpi.aggravating_factors)
            if hpi.hpi.relieving_factors and "hpi.relieving_factors" not in filled_fields:
                hpi_fields_to_fill["hpi.relieving_factors"] = ", ".join(hpi.hpi.relieving_factors)
            if hpi.hpi.timing and "hpi.timing" not in filled_fields:
                hpi_fields_to_fill["hpi.timing"] = hpi.hpi.timing
            if hpi.hpi.associated_symptoms and "hpi.associated_symptoms" not in filled_fields:
                hpi_fields_to_fill["hpi.associated_symptoms"] = ", ".join(hpi.hpi.associated_symptoms)
            
            # PMH, medications, allergies
            if hpi.pmh and "pmh" not in filled_fields:
                hpi_fields_to_fill["pmh"] = ", ".join(hpi.pmh)
            if hpi.medications and "medications" not in filled_fields:
                med_text = "; ".join([f"{m.name} {m.dosage or ''} {m.frequency or ''}".strip() for m in hpi.medications])
                hpi_fields_to_fill["medications"] = med_text
            if hpi.allergies and "allergies" not in filled_fields:
                hpi_fields_to_fill["allergies"] = ", ".join(hpi.allergies)
            
            state["hpi_fields"] = hpi_fields_to_fill
        
        # Extract DOM features
        try:
            dom_features = await page.evaluate("""
                () => {
                    const inputs = document.querySelectorAll('input, textarea, select');
                    return {
                        num_inputs: document.querySelectorAll('input[type="text"], input[type="number"]').length,
                        num_textareas: document.querySelectorAll('textarea').length,
                        num_selects: document.querySelectorAll('select').length,
                        total_form_elements: inputs.length
                    };
                }
            """)
            state["dom_features"] = dom_features
        except Exception:
            state["dom_features"] = {"num_inputs": 0, "num_textareas": 0, "num_selects": 0, "total_form_elements": 0}
        
        return state
    
    @staticmethod
    def generate_actions(
        state: Dict[str, Any],
        adapter: Optional[BaseEHRAdapter]
    ) -> List[Dict[str, Any]]:
        """
        Generate candidate actions from state.
        
        Args:
            state: Current state
            adapter: EHR adapter
            
        Returns:
            List of candidate actions
        """
        actions = []
        hpi_fields = state.get("hpi_fields", {})
        available_fields = state.get("available_fields", [])
        
        if not adapter:
            return actions
        
        selectors = adapter.get_field_selectors()
        
        # Generate TYPE actions for each unfilled HPI field
        for field_path, value in hpi_fields.items():
            if field_path in available_fields:
                selector = selectors.get(field_path)
                if selector:
                    # Try first selector from comma-separated list
                    primary_selector = selector.split(",")[0].strip()
                    
                    actions.append({
                        "type": "TYPE",
                        "field_path": field_path,
                        "selector": primary_selector,
                        "value": str(value)
                    })
        
        # If no actions, generate wait action
        if not actions:
            actions.append({
                "type": "WAIT",
                "field_path": "",
                "selector": "",
                "value": ""
            })
        
        return actions





