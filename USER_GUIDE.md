# Voice EHR Assistant - User Guide

## Overview

The **Voice EHR Assistant** is a backend API system that allows healthcare providers to:
1. **Record or upload voice notes** describing patient encounters
2. **Automatically transcribe** speech to text using Whisper STT
3. **Extract structured medical data** (HPI - History of Present Illness) from the transcript
4. **Automatically fill EHR forms** using intelligent browser automation

The system processes voice input through multiple stages:
```
Audio → Speech-to-Text → HPI Extraction → Validation → EHR Form Filling
```

---

## Quick Start

### 1. Start the Server

After installation (see README.md), start the server using one of these methods:

```bash
# Method 1: Using the installed command
voice-ehr-assistant

# Method 2: Using Python module
python -m api.main

# Method 3: Using uvicorn directly
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

The server will start on `http://localhost:8000` by default.

### 2. Access API Documentation

Once running, visit:
- **Swagger UI**: `http://localhost:8000/docs` (Interactive API testing)
- **ReDoc**: `http://localhost:8000/redoc` (Alternative documentation)

---

## User Workflow

### Step 1: Upload Audio File

**Endpoint**: `POST /api/v1/audio/upload`

Upload an audio file containing the doctor's voice notes. Supported formats: `.wav`, `.mp3`, `.flac`, `.m4a`

**Example Request** (using curl):
```bash
curl -X POST "http://localhost:8000/api/v1/audio/upload" \
  -F "file=@patient_encounter.wav"
```

**Response**:
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "file_path": "/tmp/voice_ehr_audio/550e8400-e29b-41d4-a716-446655440000.wav",
  "filename": "patient_encounter.wav",
  "size": 1234567
}
```

**Save the `session_id`** - you'll need it for all subsequent steps!

---

### Step 2: Transcribe Audio

**Endpoint**: `POST /api/v1/transcription`

Convert the audio file to text using Whisper STT.

**Example Request**:
```bash
curl -X POST "http://localhost:8000/api/v1/transcription" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "file_path": "/tmp/voice_ehr_audio/550e8400-e29b-41d4-a716-446655440000.wav"
  }'
```

**Response**:
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "transcript": "Patient presents with chest pain for 3 days. Pain is sharp, 7/10 severity, worse with deep breathing...",
  "confidence": 0.95,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

---

### Step 3: Extract HPI (History of Present Illness)

**Endpoint**: `POST /api/v1/hpi/extract`

Extract structured medical data from the transcript. The system uses:
- **Rule-based detection** for common medical terms
- **LLM normalization** for ambiguous fields

**Example Request**:
```bash
curl -X POST "http://localhost:8000/api/v1/hpi/extract" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "transcript": "Patient presents with chest pain for 3 days...",
    "specialty": "cardiology"
  }'
```

**Response** (HPI structure):
```json
{
  "patient_id": null,
  "encounter_date": "2024-01-15",
  "hpi": {
    "chief_complaint": "Chest pain",
    "onset": "3 days ago",
    "location": "Chest",
    "duration": "3 days",
    "character": "Sharp",
    "aggravating_factors": ["Deep breathing"],
    "alleviating_factors": [],
    "severity": "7/10",
    "timing": "Continuous",
    "context": null,
    "associated_symptoms": []
  },
  "review_of_systems": {},
  "past_medical_history": [],
  "medications": [],
  "allergies": []
}
```

**Specialty Options**: `"general"`, `"cardiology"`, `"orthopedics"`, `"pediatrics"`, etc. (affects completeness validation)

---

### Step 4: Review and Edit HPI (Optional)

You can manually edit any field before syncing to the EHR:

**Endpoint**: `PUT /api/v1/hpi/{session_id}/field`

**Example Request**:
```bash
curl -X PUT "http://localhost:8000/api/v1/hpi/550e8400-e29b-41d4-a716-446655440000/field" \
  -H "Content-Type: application/json" \
  -d '{
    "field_path": "hpi.severity",
    "value": "8/10"
  }'
```

**Get Current HPI**:
```bash
curl "http://localhost:8000/api/v1/hpi/550e8400-e29b-41d4-a716-446655440000"
```

---

### Step 5: Validate Completeness

**Endpoint**: `POST /api/v1/hpi/{session_id}/validate?specialty=cardiology`

Check if all required fields are filled according to OLDCARTS template and specialty-specific requirements.

**Example Request**:
```bash
curl -X POST "http://localhost:8000/api/v1/hpi/550e8400-e29b-41d4-a716-446655440000/validate?specialty=cardiology"
```

**Response**:
```json
{
  "is_complete": true,
  "completeness_score": 0.95,
  "missing_required": [],
  "missing_recommended": ["context"],
  "warnings": []
}
```

---

### Step 6: Sync to EHR

**Endpoint**: `POST /api/v1/automation/sync`

**⚠️ IMPORTANT**: This step requires explicit confirmation and will fill forms in your EHR system!

**Example Request**:
```bash
curl -X POST "http://localhost:8000/api/v1/automation/sync" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "550e8400-e29b-41d4-a716-446655440000",
    "ehr_url": "https://your-ehr-system.com/patient/12345/encounter",
    "confirm": true
  }'
```

**What Happens**:
1. Browser launches (headless or visible, based on config)
2. System navigates to the EHR URL
3. EHR system is auto-detected (Epic, Cerner, EMIS, or manual)
4. HPI fields are automatically filled using intelligent browser automation
5. Progress updates are sent via WebSocket (if connected)

**Response**:
```json
{
  "success": true,
  "fields_filled": 12,
  "fields_failed": 0,
  "adapter_used": "Epic",
  "duration_seconds": 45.2
}
```

---

## Real-Time Updates via WebSocket

For live updates during transcription and EHR filling, connect to the WebSocket:

**Endpoint**: `WS /ws/{session_id}`

**Example** (JavaScript):
```javascript
const sessionId = "550e8400-e29b-41d4-a716-446655440000";
const ws = new WebSocket(`ws://localhost:8000/ws/${sessionId}`);

ws.onmessage = (event) => {
  const message = JSON.parse(event.data);
  
  switch(message.type) {
    case "transcription":
      console.log("Transcript update:", message.data);
      break;
    case "hpi_update":
      console.log("HPI field updated:", message.data);
      break;
    case "completeness":
      console.log("Completeness check:", message.data);
      break;
    case "automation_progress":
      console.log("EHR filling progress:", message.data);
      break;
    case "error":
      console.error("Error:", message.data);
      break;
  }
};
```

**Message Types**:
- `transcription`: Real-time transcription updates
- `hpi_update`: HPI field extraction updates
- `completeness`: Completeness validation results
- `automation_progress`: EHR form filling progress
- `error`: Error notifications

---

## Automation Control

### Check Automation Status

**Endpoint**: `GET /api/v1/automation/status`

```bash
curl "http://localhost:8000/api/v1/automation/status"
```

**Response**:
```json
{
  "browser_launched": true,
  "adapter_loaded": true,
  "adapter_name": "Epic",
  "is_paused": false,
  "safe_mode": true
}
```

### Pause Automation

**Endpoint**: `POST /api/v1/automation/pause`

Pause the automation if you need to manually intervene.

### Resume Automation

**Endpoint**: `POST /api/v1/automation/resume`

Resume paused automation.

### Debug Information

**Endpoint**: `GET /api/v1/automation/debug`

Get detailed information about policy decisions and action selection (if using policy model).

---

## Error Recovery

If automation encounters errors, you can recover:

**Endpoint**: `POST /api/v1/error_recovery/retry`

**Endpoint**: `POST /api/v1/error_recovery/skip`

**Endpoint**: `POST /api/v1/error_recovery/manual_fill`

See the error recovery routes for details.

---

## Complete Example Workflow (Python)

```python
import requests
import json

BASE_URL = "http://localhost:8000/api/v1"

# Step 1: Upload audio
with open("patient_encounter.wav", "rb") as f:
    upload_response = requests.post(
        f"{BASE_URL}/audio/upload",
        files={"file": f}
    )
session_id = upload_response.json()["session_id"]
file_path = upload_response.json()["file_path"]

# Step 2: Transcribe
transcribe_response = requests.post(
    f"{BASE_URL}/transcription",
    json={
        "session_id": session_id,
        "file_path": file_path
    }
)
transcript = transcribe_response.json()["transcript"]

# Step 3: Extract HPI
hpi_response = requests.post(
    f"{BASE_URL}/hpi/extract",
    json={
        "session_id": session_id,
        "transcript": transcript,
        "specialty": "cardiology"
    }
)
hpi = hpi_response.json()

# Step 4: Validate
validate_response = requests.post(
    f"{BASE_URL}/hpi/{session_id}/validate?specialty=cardiology"
)
completeness = validate_response.json()

# Step 5: Sync to EHR (requires confirmation!)
sync_response = requests.post(
    f"{BASE_URL}/automation/sync",
    json={
        "session_id": session_id,
        "ehr_url": "https://your-ehr.com/patient/12345",
        "confirm": True
    }
)
result = sync_response.json()
print(f"Filled {result['fields_filled']} fields successfully!")
```

---

## Configuration

Key settings in `.env` file:

```env
# Whisper STT
WHISPER_MODEL_NAME=small          # tiny, base, small, medium, large
WHISPER_DEVICE=cuda                 # cpu or cuda

# Browser
BROWSER_HEADLESS=true               # Run browser in background
SAFE_MODE=true                      # Prevent overwriting existing data

# EHR
DEFAULT_EHR_ADAPTER=auto            # auto, epic, cerner, emis
EHR_AUTO_DETECT=true                # Auto-detect EHR system

# Server
HOST=0.0.0.0
PORT=8000
```

---

## Safety Features

1. **Safe Mode**: Prevents overwriting existing EHR data (enabled by default)
2. **Explicit Confirmation**: EHR sync requires `confirm: true` in request
3. **Pause/Resume**: Control automation at any time
4. **Manual Override**: Edit HPI fields before syncing
5. **Audit Logging**: All actions are logged for compliance
6. **Error Recovery**: Retry, skip, or manually fill failed fields

---

## Supported EHR Systems

- **Epic**: Auto-detected via Epic-specific selectors
- **Cerner**: Auto-detected via Cerner-specific selectors
- **EMIS**: Auto-detected via EMIS-specific selectors
- **Custom**: Can be extended with new adapters

---

## Troubleshooting

### Audio Upload Fails
- Check file format (must be .wav, .mp3, .flac, or .m4a)
- Verify file size is reasonable

### Transcription Fails
- Ensure Whisper model is downloaded (happens automatically on first use)
- Check `WHISPER_DEVICE` setting matches your hardware

### EHR Sync Fails
- Verify EHR URL is accessible
- Check browser automation status: `GET /api/v1/automation/status`
- Ensure EHR adapter is detected correctly
- Check safe mode settings

### WebSocket Connection Issues
- Verify session_id is valid
- Check CORS settings if connecting from browser

---

## Next Steps

- Review API documentation at `http://localhost:8000/docs`
- Test with simulated EHR: `python -m tests.simulated_ehr.test_ehr_environment`
- Customize HPI extraction rules in `services/field_detector.py`
- Add new EHR adapters in `adapters/` directory

---

## Support

For detailed technical information, see:
- `README.md` - Installation and architecture
- `docs/GRPO_TRAINING.md` - Policy model training
- `docs/TRAINING_CONFIG.md` - Training configuration

