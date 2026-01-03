# Voice EHR Assistant - Backend API

A Python backend API for an edge-deployable Voice EHR Assistant system. This system processes doctor speech through Whisper STT, extracts HPI (History of Present Illness) data via rule-based + LLM approach, validates completeness, and safely fills EHR forms using GRPO-trained browser automation.

## Architecture Overview

The system follows a modular microservices architecture:

```
Audio Input → Whisper STT → Utterance Chunking → Rule-based Field Detection 
→ Edge LLM Normalization → HPI JSON → Completeness Checker → Browser Automation → EHR
```

## Features

- **Edge STT**: OpenAI Whisper for local speech-to-text processing
- **HPI Extraction**: Rule-based + LLM approach for extracting structured medical data
- **Completeness Validation**: OLDCARTS template validation with specialty-specific templates
- **Browser Automation**: Playwright-based automation with EHR adapters (Epic, Cerner, EMIS)
- **Responsible AI**: Comprehensive audit logging, explainability, and privacy-preserving design
- **Real-time Updates**: WebSocket support for live transcription and HPI updates

## Technology Stack

- **Python 3.9+**
- **FastAPI**: Modern async web framework
- **Whisper**: OpenAI Whisper for speech-to-text
- **Playwright**: Browser automation
- **spaCy**: NLP and text chunking
- **Pydantic**: Data validation
- **WebSocket**: Real-time communication

## Installation

### Prerequisites

- Python 3.9 or higher
- [uv](https://github.com/astral-sh/uv) (recommended) or pip for package management
- PyTorch (automatically installed with Whisper)
- Playwright browsers (installed automatically)

### Setup with uv (Recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver written in Rust.

1. **Install uv** (if not already installed):
   ```bash
   # On macOS and Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   
   # On Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   
   # Or with pip
   pip install uv
   ```

2. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd voice-ehr-assistant
   ```

3. **Create virtual environment and install dependencies**
   ```bash
   # Create virtual environment and install all dependencies
   uv venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   
   # Install core dependencies
   uv pip install -e .
   
   # Install optional dependencies (choose based on your needs)
   uv pip install -e ".[rl-env,hf-grpo]"  # For RL training
   uv pip install -e ".[liquid-ai]"       # For Liquid AI LFM2
   uv pip install -e ".[llm]"             # For alternative LLM backends
   uv pip install -e ".[all]"             # Install everything
   ```

4. **Sync dependencies** (creates/updates uv.lock):
   ```bash
   uv sync
   ```

5. **Install spaCy English model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

6. **Install Playwright browsers**
   ```bash
   playwright install chromium
   ```

7. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

8. **Whisper will download models automatically** on first use (or you can pre-download them)

### Setup with pip (Alternative)

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd voice-ehr-assistant
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install spaCy English model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

5. **Install Playwright browsers**
   ```bash
   playwright install chromium
   ```

6. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

7. **Whisper will download models automatically** on first use (or you can pre-download them)

## Configuration

Configuration is managed via environment variables (see `.env.example`):

### Key Settings

- **WHISPER_MODEL_NAME**: Whisper model size (`tiny`, `base`, `small`, `medium`, or `large`)
- **WHISPER_DEVICE**: Device for inference (`cpu` or `cuda`)
- **LLM_PROVIDER**: LLM provider (`ollama`, `llama_cpp`, or `onnx`)
- **LLM_MODEL_PATH**: Path to LLM model
- **BROWSER_HEADLESS**: Run browser in headless mode
- **SAFE_MODE**: Prevent overwriting existing EHR data
- **DEFAULT_EHR_ADAPTER**: Default EHR adapter (`auto`, `epic`, `cerner`, `emis`)

## Running the Server

### Entry Points

The application has multiple ways to start:

1. **Using the installed command** (after `uv pip install -e .` or `pip install -e .`):
   ```bash
   voice-ehr-assistant
   ```

2. **Using Python module**:
   ```bash
   python -m api.main
   ```

3. **Using uvicorn directly**:
   ```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### Production

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

## API Documentation

Once the server is running, API documentation is available at:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### Key Endpoints

#### Audio & Transcription
- `POST /api/v1/audio/upload` - Upload audio file
- `POST /api/v1/transcription` - Transcribe audio

#### HPI Extraction
- `POST /api/v1/hpi/extract` - Extract HPI from transcript
- `GET /api/v1/hpi/{session_id}` - Get HPI structure
- `PUT /api/v1/hpi/{session_id}/field` - Manual field edit
- `POST /api/v1/hpi/{session_id}/validate` - Check completeness

#### Browser Automation
- `POST /api/v1/automation/sync` - Sync HPI to EHR
- `GET /api/v1/automation/status` - Get automation status
- `POST /api/v1/automation/pause` - Pause automation
- `POST /api/v1/automation/resume` - Resume automation
- `GET /api/v1/automation/debug` - Get policy debug info

#### WebSocket
- `WS /ws/{session_id}` - Real-time updates

See API documentation for detailed request/response schemas.

## GRPO Policy Model Training

The system supports **Group Relative Policy Optimization (GRPO)** training for intelligent browser automation. The policy learns to select optimal actions (click, type, select) based on EHR state and HPI data.

### Training with Hugging Face TRL (Recommended)

The system now uses **Hugging Face's TRL (Transformers Reinforcement Learning)** library for GRPO training. This provides a robust, production-ready training pipeline.

#### Setup

1. **Install Hugging Face dependencies**:
   ```bash
   pip install transformers trl accelerate peft datasets
   ```

2. **Configure training** in `.env`:
   ```env
   USE_HF_GRPO_TRAINER=true
   HUGGINGFACE_MODEL_NAME=microsoft/Phi-3-mini-4k-instruct
   LLM_DEVICE=cpu  # or cuda if GPU available
   ```

3. **Train the policy**:
   ```bash
   # Install BrowserGym dependencies
   pip install browsergym openenv gymnasium
   playwright install
   
   # Optionally start simulated EHR (for testing)
   python -m tests.simulated_ehr.test_ehr_environment
   
   # Train policy using TRL GRPO
   python scripts/train_policy.py
   ```

#### How TRL GRPO Works

1. **Episode Collection**: The trainer collects episodes using BrowserGym/OpenEnv, generating state-action-reward sequences
2. **Dataset Preparation**: Episodes are converted to prompts using `GRPODatasetAdapter`
3. **Reward Function**: `GRPORewardFunction` evaluates model completions based on:
   - Valid JSON action format
   - Action reasonableness
   - Action-level rewards from `RewardCalculator`
   - Completion quality and coherence
4. **GRPO Training**: TRL's `GRPOTrainer` generates multiple completions per prompt, ranks them by rewards, and updates the model using group relative comparisons

#### Training Features

- **Automatic fallback**: Falls back to custom GRPO if TRL is not available
- **Flexible model support**: Works with any Hugging Face transformer model (Phi-3, Llama, Mistral, etc.)
- **PEFT/LoRA support**: Optional parameter-efficient fine-tuning for smaller models
- **Comprehensive reward signals**: Combines action-level and completion-level rewards

### Legacy: Liquid AI LFM2-350

The system also supports **Liquid AI's LFM2-350** model as an alternative policy (without TRL training).

1. **Enable policy model** in `.env`:
   ```env
   USE_POLICY_MODEL=true
   LLM_PROVIDER=liquid_ai
   ```

2. **Install Liquid AI LFM2**:
   ```bash
   pip install lfm2
   ```

### Policy Model Architecture

- **Model**: Hugging Face transformer (default: Phi-3-mini) or Liquid AI LFM2-350
- **State Representation**: Natural language description of browser/EHR state (URL, available fields, DOM structure, HPI fields to fill)
- **Action Selection**: Model analyzes state and candidate actions, selects best action with reasoning
- **Training**: GRPO with reward signals from successful field fills (via TRL or custom implementation)
- **Explainability**: Natural language explanations for why each action was selected

### Reward Function

The policy is trained with rewards based on:
- Successful field fills: +1.0
- Failed actions: -2.0
- Progress rewards: +0.3 per field completed
- Completion bonus: +2.0 for filling all fields
- Efficiency penalties for overwriting data

## RL Training Environment

The system uses **BrowserGym via OpenEnv** for reinforcement learning training. This provides a standardized, gym-compatible interface for browser automation tasks.

### BrowserGym/OpenEnv Setup

1. **Install dependencies**:
   ```bash
   pip install browsergym openenv gymnasium
   playwright install  # BrowserGym requires Playwright
   ```

2. **Training with BrowserGym**:
   ```bash
   # The trainer automatically uses BrowserGym if available
   python scripts/train_policy.py
   ```

### Environment Architecture

- **BrowserGym**: Provides web automation gym environment
- **OpenEnv**: Standardized RL interface (reset, step, state)
- **EHR Task**: Custom task specification for EHR form filling
- **Reward Function**: Success-based rewards with progress tracking

The environment wraps BrowserGym's open-ended task format with EHR-specific goals and state extraction.

### Testing

### Simulated EHR Environment

A simulated EHR environment is provided for safe testing and policy training:

```bash
python -m tests.simulated_ehr.test_ehr_environment
```

The trainer can use either:
- **BrowserGym** (recommended): Standardized RL environment
- **Direct Browser Automation**: Fallback if BrowserGym not available

This starts a test EHR server on `http://127.0.0.1:8080` with form fields matching the expected selectors.

### Unit Tests

```bash
pytest tests/unit/
```

### Integration Tests

```bash
pytest tests/integration/
```

## Responsible AI Considerations

This system implements Responsible AI principles:

### 1. Transparency
- Debug endpoints show policy decisions and confidence scores
- Comprehensive audit logging of all actions
- LLM reasoning logged for explainability

### 2. User Control
- Pause/resume functionality
- Manual field override before sync
- Explicit confirmation required for EHR sync
- All actions are reversible

### 3. Safety & Reliability
- Safe mode prevents overwriting existing EHR data
- Error recovery with retry, skip, and manual fill options
- Completeness validation before submission
- Simulated environment for safe testing

### 4. Privacy & Security
- All processing runs locally (edge deployment)
- PHI never transmitted externally
- Local encryption for stored logs
- Audit trail with tamper detection

### 5. Fairness & Bias
- Framework for bias testing on medical terminology
- Feedback loop for model improvement
- Specialty-specific templates

## Project Structure

```
voice-ehr-assistant/
├── api/                    # FastAPI application
│   ├── main.py            # Application entry point
│   ├── routes/            # API route handlers
│   └── websocket.py       # WebSocket handler
├── services/              # Core business logic
│   ├── stt_service.py     # Whisper STT wrapper
│   ├── chunker_service.py # Utterance chunking
│   ├── field_detector.py  # Rule-based extraction
│   ├── llm_service.py     # Edge LLM inference
│   ├── completeness_checker.py # OLDCARTS validation
│   ├── browser_automation.py   # Playwright automation
│   ├── state_extractor.py # State representation for policy
│   ├── reward_calculator.py # Reward function for training
│   └── trainer.py         # Policy training infrastructure
├── adapters/              # EHR adapters
│   ├── base_adapter.py    # Abstract base class
│   ├── epic_adapter.py
│   ├── cerner_adapter.py
│   └── emis_adapter.py
├── models/                # Data models
│   ├── hpi_schema.py      # Pydantic HPI schemas
│   └── policy_model.py    # GRPO policy neural network
├── scripts/               # Training and utility scripts
│   └── train_policy.py    # Policy training script
├── config/                # Configuration
│   └── settings.py        # Settings management
├── utils/                 # Utilities
│   ├── logging.py         # Audit logging
│   └── encryption.py      # Encryption utilities
└── tests/                 # Tests
    ├── unit/
    ├── integration/
    └── simulated_ehr/
```

## Development

### Adding a New EHR Adapter

1. Create new adapter class in `adapters/`:
   ```python
   from adapters.base_adapter import BaseEHRAdapter
   
   class NewEHRAdapter(BaseEHRAdapter):
       def get_ehr_name(self) -> str:
           return "NewEHR"
       
       async def detect_ehr(self) -> bool:
           # Detection logic
           pass
       
       def get_field_selectors(self) -> Dict[str, str]:
           # Return CSS selectors
           pass
       
       # Implement other abstract methods
   ```

2. Register in `services/browser_automation.py`

### Adding a New Specialty Template

Update `services/completeness_checker.py` to add specialty-specific templates:

```python
"new_specialty": {
    "required_fields": [...],
    "recommended_fields": [...]
}
```

## Troubleshooting

### Whisper Model Issues
- Whisper models are downloaded automatically on first use
- Check internet connection for first-time model download
- Models are cached in `~/.cache/whisper/` directory
- For offline use, pre-download models: `whisper --model tiny --help` (triggers download)

### spaCy Model Missing
```bash
python -m spacy download en_core_web_sm
```

### Playwright Browser Issues
```bash
playwright install chromium
```

### EHR Detection Failing
- Verify EHR URL is accessible
- Check EHR adapter selectors match actual page structure
- Use debug endpoint to inspect page elements

## License

[Add your license here]

## Contributing

[Add contributing guidelines here]

## Support

[Add support information here]

