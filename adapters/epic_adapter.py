"""Epic EHR adapter."""
from typing import Dict, Any
from playwright.async_api import Page, BrowserContext

from adapters.base_adapter import BaseEHRAdapter
from models.hpi_schema import HPI


class EpicAdapter(BaseEHRAdapter):
    """Adapter for Epic EHR system."""
    
    def get_ehr_name(self) -> str:
        """Return EHR system name."""
        return "Epic"
    
    async def detect_ehr(self) -> bool:
        """Detect if current page is Epic EHR."""
        try:
            # Epic-specific detection logic
            # Check for Epic-specific DOM elements or URLs
            url = self.page.url
            
            # Epic URLs often contain "epic" or "mychart"
            if "epic" in url.lower() or "mychart" in url.lower():
                return True
            
            # Check for Epic-specific elements
            epic_indicators = [
                '[data-testid*="epic"]',
                '.epic-component',
                '[class*="Epic"]',
            ]
            
            for indicator in epic_indicators:
                element = await self.page.query_selector(indicator)
                if element:
                    return True
            
            return False
            
        except Exception:
            return False
    
    def get_field_selectors(self) -> Dict[str, str]:
        """Get CSS selectors for Epic HPI fields."""
        return {
            "chief_complaint": '#chief-complaint-input, input[name*="chief"], input[id*="cc"]',
            "hpi.onset": '#hpi-onset, input[name*="onset"], textarea[name*="onset"]',
            "hpi.location": '#hpi-location, input[name*="location"], textarea[name*="location"]',
            "hpi.duration": '#hpi-duration, input[name*="duration"]',
            "hpi.characteristics": '#hpi-characteristics, textarea[name*="characteristics"]',
            "hpi.severity": '#hpi-severity, input[name*="severity"], select[name*="severity"]',
            "hpi.radiation": '#hpi-radiation, textarea[name*="radiation"]',
            "hpi.aggravating_factors": '#hpi-aggravating, textarea[name*="aggravating"]',
            "hpi.relieving_factors": '#hpi-relieving, textarea[name*="relieving"]',
            "hpi.timing": '#hpi-timing, textarea[name*="timing"]',
            "hpi.associated_symptoms": '#hpi-associated, textarea[name*="associated"]',
            "pmh": '#pmh-input, textarea[name*="pmh"], textarea[name*="past_medical"]',
            "medications": '#medications-input, textarea[name*="medications"], textarea[name*="meds"]',
            "allergies": '#allergies-input, input[name*="allergies"], textarea[name*="allergies"]',
        }
    
    async def fill_field(self, field_path: str, value: Any) -> Dict[str, Any]:
        """Fill a single HPI field in Epic."""
        try:
            selectors = self.get_field_selectors()
            selector = selectors.get(field_path)
            
            if not selector:
                return {
                    "success": False,
                    "error": f"No selector found for field: {field_path}"
                }
            
            # Try multiple selectors (comma-separated)
            selector_list = [s.strip() for s in selector.split(',')]
            element = None
            
            for sel in selector_list:
                try:
                    element = await self.page.query_selector(sel)
                    if element:
                        break
                except Exception:
                    continue
            
            if not element:
                return {
                    "success": False,
                    "error": f"Could not find element for field: {field_path}"
                }
            
            # Determine element type and fill accordingly
            tag_name = await element.evaluate("el => el.tagName.toLowerCase()")
            input_type = await element.get_attribute("type") if tag_name == "input" else None
            
            if tag_name == "select":
                await element.select_option(str(value))
            elif tag_name == "textarea":
                await element.fill(str(value))
            elif input_type in ["text", "number", None]:
                await element.fill(str(value))
            elif input_type == "checkbox":
                await element.set_checked(bool(value))
            else:
                await element.fill(str(value))
            
            # Small delay to ensure value is set
            await self.page.wait_for_timeout(100)
            
            return {
                "success": True,
                "field": field_path,
                "value": str(value),
                "explainability": {
                    "selector_used": selector,
                    "element_type": tag_name
                }
            }
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "field": field_path
            }
    
    async def fill_hpi(self, hpi: HPI) -> Dict[str, Any]:
        """Fill complete HPI structure in Epic."""
        results = {}
        
        # Fill chief complaint
        if hpi.chief_complaint:
            results["chief_complaint"] = await self.fill_field("chief_complaint", hpi.chief_complaint)
        
        # Fill HPI details
        if hpi.hpi.onset:
            results["hpi.onset"] = await self.fill_field("hpi.onset", hpi.hpi.onset)
        if hpi.hpi.location:
            results["hpi.location"] = await self.fill_field("hpi.location", hpi.hpi.location)
        if hpi.hpi.duration:
            results["hpi.duration"] = await self.fill_field("hpi.duration", hpi.hpi.duration)
        if hpi.hpi.characteristics:
            results["hpi.characteristics"] = await self.fill_field("hpi.characteristics", hpi.hpi.characteristics)
        if hpi.hpi.severity:
            results["hpi.severity"] = await self.fill_field("hpi.severity", hpi.hpi.severity)
        if hpi.hpi.radiation:
            results["hpi.radiation"] = await self.fill_field("hpi.radiation", hpi.hpi.radiation)
        if hpi.hpi.aggravating_factors:
            agg_text = ", ".join(hpi.hpi.aggravating_factors)
            results["hpi.aggravating_factors"] = await self.fill_field("hpi.aggravating_factors", agg_text)
        if hpi.hpi.relieving_factors:
            rel_text = ", ".join(hpi.hpi.relieving_factors)
            results["hpi.relieving_factors"] = await self.fill_field("hpi.relieving_factors", rel_text)
        if hpi.hpi.timing:
            results["hpi.timing"] = await self.fill_field("hpi.timing", hpi.hpi.timing)
        if hpi.hpi.associated_symptoms:
            sym_text = ", ".join(hpi.hpi.associated_symptoms)
            results["hpi.associated_symptoms"] = await self.fill_field("hpi.associated_symptoms", sym_text)
        
        # Fill PMH
        if hpi.pmh:
            pmh_text = ", ".join(hpi.pmh)
            results["pmh"] = await self.fill_field("pmh", pmh_text)
        
        # Fill medications
        if hpi.medications:
            med_text = "; ".join([f"{m.name} {m.dosage or ''} {m.frequency or ''}".strip() for m in hpi.medications])
            results["medications"] = await self.fill_field("medications", med_text)
        
        # Fill allergies
        if hpi.allergies:
            allergies_text = ", ".join(hpi.allergies)
            results["allergies"] = await self.fill_field("allergies", allergies_text)
        
        return results





