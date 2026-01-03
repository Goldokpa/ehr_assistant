"""Simulated EHR environment for testing browser automation."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

# Create a simple FastAPI app for simulated EHR
simulated_ehr_app = FastAPI(title="Simulated EHR Environment")


@simulated_ehr_app.get("/", response_class=HTMLResponse)
async def ehr_home():
    """Simulated EHR home page."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Simulated EHR - Voice EHR Assistant Testing</title>
        <style>
            body { font-family: Arial, sans-serif; padding: 20px; }
            .form-group { margin: 15px 0; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            input, textarea, select { width: 100%; padding: 8px; box-sizing: border-box; }
            textarea { min-height: 60px; }
            button { padding: 10px 20px; background: #007bff; color: white; border: none; cursor: pointer; }
        </style>
    </head>
    <body>
        <h1>Simulated EHR - Patient Note Entry</h1>
        <form id="ehr-form">
            <div class="form-group">
                <label for="chief-complaint-input">Chief Complaint</label>
                <input type="text" id="chief-complaint-input" name="chief_complaint" />
            </div>
            
            <h2>History of Present Illness (HPI)</h2>
            
            <div class="form-group">
                <label for="hpi-onset">Onset</label>
                <input type="text" id="hpi-onset" name="onset" />
            </div>
            
            <div class="form-group">
                <label for="hpi-location">Location</label>
                <input type="text" id="hpi-location" name="location" />
            </div>
            
            <div class="form-group">
                <label for="hpi-duration">Duration</label>
                <input type="text" id="hpi-duration" name="duration" />
            </div>
            
            <div class="form-group">
                <label for="hpi-characteristics">Characteristics</label>
                <textarea id="hpi-characteristics" name="characteristics"></textarea>
            </div>
            
            <div class="form-group">
                <label for="hpi-severity">Severity</label>
                <select id="hpi-severity" name="severity">
                    <option value="">Select...</option>
                    <option value="1-3">Mild (1-3/10)</option>
                    <option value="4-6">Moderate (4-6/10)</option>
                    <option value="7-10">Severe (7-10/10)</option>
                </select>
            </div>
            
            <div class="form-group">
                <label for="hpi-radiation">Radiation</label>
                <textarea id="hpi-radiation" name="radiation"></textarea>
            </div>
            
            <div class="form-group">
                <label for="hpi-aggravating">Aggravating Factors</label>
                <textarea id="hpi-aggravating" name="aggravating"></textarea>
            </div>
            
            <div class="form-group">
                <label for="hpi-relieving">Relieving Factors</label>
                <textarea id="hpi-relieving" name="relieving"></textarea>
            </div>
            
            <div class="form-group">
                <label for="hpi-timing">Timing</label>
                <textarea id="hpi-timing" name="timing"></textarea>
            </div>
            
            <div class="form-group">
                <label for="hpi-associated">Associated Symptoms</label>
                <textarea id="hpi-associated" name="associated"></textarea>
            </div>
            
            <h2>Additional Information</h2>
            
            <div class="form-group">
                <label for="pmh-input">Past Medical History</label>
                <textarea id="pmh-input" name="pmh"></textarea>
            </div>
            
            <div class="form-group">
                <label for="medications-input">Medications</label>
                <textarea id="medications-input" name="medications"></textarea>
            </div>
            
            <div class="form-group">
                <label for="allergies-input">Allergies</label>
                <input type="text" id="allergies-input" name="allergies" />
            </div>
            
            <button type="submit">Submit Note</button>
        </form>
        
        <script>
            document.getElementById('ehr-form').addEventListener('submit', function(e) {
                e.preventDefault();
                alert('Note submitted successfully! (Simulated)');
            });
        </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(simulated_ehr_app, host="127.0.0.1", port=8080)





