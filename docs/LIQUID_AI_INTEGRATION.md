# Liquid AI Browser Control Integration

This document describes how the Voice EHR Assistant has been enhanced to follow Liquid AI's browser control patterns from their cookbook examples.

## Overview

The system now uses **direct action generation** following Liquid AI's browser control approach, where the LLM (LFM2-350M) generates actions directly from observations rather than selecting from pre-generated candidates.

## Key Changes

### 1. Direct Action Generation

**Before (Candidate Selection):**
```python
# Generate candidate actions first
candidate_actions = StateExtractor.generate_actions(state, adapter)
# Then select one
policy_result = policy_model.predict_action(obs, candidate_actions)
```

**After (Liquid AI Pattern):**
```python
# LLM generates action directly from observation
action_result = policy_model.generate_action(observation)
# No pre-generated candidates needed
```

### 2. Enhanced Prompt Structure

The new `_build_liquid_ai_prompt()` method follows Liquid AI's style:

```
You are controlling a web browser to fill out a medical EHR form.

TASK: {utterance}

CURRENT PAGE STATE:
Visual: {visual_description}
Interactive Elements:
  - {element descriptions}

Fields to Fill:
  - {field}: {value}

Generate the next browser action in JSON format:
{
    "action": "click" | "type" | "select" | "wait" | "navigate",
    "target": "element_id or selector",
    "value": "text to type (if applicable)",
    "reasoning": "why this action"
}
```

### 3. Simplified Action Format

**Liquid AI Action Format:**
```json
{
    "action": "type",
    "target": "patient_name_input",
    "value": "John Doe",
    "reasoning": "Fill patient name field"
}
```

This is simpler and more direct than the previous format with field_path, selector, etc.

## Architecture

### Policy Model (`models/policy_model.py`)

**New Methods:**
- `generate_action(observation)` - Main method for direct action generation
- `_build_liquid_ai_prompt(observation)` - Builds prompts in Liquid AI style
- `_parse_action_from_response(response)` - Parses LLM JSON response

**Model:**
- **Vision Encoder**: CLIP (openai/clip-vit-base-patch32)
- **LLM**: Liquid AI LFM2-350M (liquid-ai/LFM2-350M)
- **DOM Encoder**: Custom encoder for structured DOM features

### Browser Automation (`services/browser_automation.py`)

**Updated Methods:**
- `_fill_hpi_with_policy()` - Now uses direct action generation
- `_map_liquid_ai_action_to_adapter()` - Maps Liquid AI format to adapter format
- `_execute_liquid_ai_action()` - Executes Liquid AI generated actions
- `_find_field_path_from_target()` - Finds field paths from targets

### Training (`services/trainer.py`)

**Updated:**
- `_policy_action_selection()` - Prefers direct generation, falls back to candidate selection
- Works with both BrowserGym and direct browser automation

## Benefits

1. **Simpler Logic**: No need to pre-generate candidate actions
2. **More Flexible**: LLM can generate any valid action, not limited to candidates
3. **Better Alignment**: Follows Liquid AI's proven browser control patterns
4. **Smaller Model**: LFM2-350M is more efficient than Phi-3-mini
5. **Direct Control**: LLM has full control over action generation

## Usage

### Basic Usage

```python
from models.policy_model import get_policy_model

policy_model = get_policy_model()

# Create observation
observation = {
    "screenshot": screenshot_array,  # RGB image
    "dom_elements": dom_elements_list,
    "utterance": "Fill patient name field",
    "fields": (("patient_name", "John Doe"),)
}

# Generate action directly
action = policy_model.generate_action(observation)
# Returns: {"action": "type", "target": "...", "value": "...", "reasoning": "..."}
```

### In Browser Automation

The browser automation service automatically uses direct generation:

```python
# Automatically uses generate_action() when use_policy=True
result = await browser_automation_service.fill_hpi(
    hpi,
    session_id="session_123",
    use_policy=True
)
```

## Training

GRPO training still works the same way, but now collects episodes with direct action generation:

1. **Episode Collection**: Uses `generate_action()` to collect state-action pairs
2. **Dataset Preparation**: Converts to prompts with visual context (via `GRPODatasetAdapter`)
3. **GRPO Training**: Trains LFM2-350M using TRL GRPO trainer
4. **Model Improvement**: Model learns to generate better actions from rewards

## Configuration

In `config/settings.py`:

```python
vlm_llm_model: str = "liquid-ai/LFM2-350M"  # Liquid AI smaller model
llm_device: str = "cuda"  # Use GPU for faster inference
```

## Backward Compatibility

The system maintains backward compatibility:
- `predict_action()` method still exists for candidate-based selection
- Old code using candidate actions will still work
- New code should use `generate_action()` for Liquid AI pattern

## Next Steps

1. **Train on MiniWoB++**: Pre-train on MiniWoB++ tasks for general web automation
2. **Fine-tune on EHR**: Fine-tune on EHR-specific form filling tasks
3. **Evaluate Performance**: Compare direct generation vs candidate selection
4. **Optimize Prompts**: Refine prompts based on training results

## References

- [Liquid AI Cookbook - Browser Control](https://github.com/Liquid4All/cookbook/tree/example/browser-control/examples/browser-control)
- [Liquid AI LFM2 Models](https://www.liquid.ai/models)
- [MiniWoB++ Documentation](https://miniwob.farama.org/)

