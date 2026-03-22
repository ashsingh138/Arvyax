# Error Analysis & Insights

Analyzing failure cases is critical for systems dealing with human emotions. Based on our validation set, the model achieved a 65% accuracy for emotional state. However, intensity prediction struggled heavily, indicating that self-reported intensity on a 1-5 scale is highly subjective and noisy.

Below are the key failure cases extracted from our pipeline, categorized by their root causes.

## 1. Subtle Semantic Nuance & Context Switching
* **Case [ID: 771]:** *"At first kept thinking about work."* (Actual: mixed | Predicted: neutral)
* **Case [ID: 599]:** *"back to normal after ..."* (Actual: overwhelmed | Predicted: restless)
* **Insight:** TF-IDF fails to understand chronological shifts in text (e.g., "At first..."). To the model, "normal" implies a neutral or calm state, but the actual label was `overwhelmed`. 
* **Improvement:** Upgrading from TF-IDF to a lightweight on-device Small Language Model (SLM) like `all-MiniLM-L6-v2` would capture sentence-level semantics much better.

## 2. Conflicting Signals (Text vs. Metadata)
* **Case [ID: 806]:** *"felt better ..."* (Actual: overwhelmed | Predicted: mixed)
  * *Context:* Stress: 1, Energy: 1.
* **Case [ID: 535]:** *"still anxious a bit ..."* (Actual: mixed | Predicted: calm)
  * *Context:* Stress: 1, Energy: 2.
* **Insight:** In Case 535, the text explicitly says "anxious", but the user reported a Stress Level of 1 (lowest). The model likely weighted the low stress and low energy heavily, incorrectly overriding the text to predict `calm`. 
* **Improvement:** Implement an "anomaly detection" layer that flags when biometric/metadata directly contradicts explicit emotional keywords in the text. 

## 3. Ambiguous / Short Text
* **Case [ID: 677]:** *"okay session ..."* (Actual: neutral | Predicted: calm)
* **Case [ID: 1074]:** *"a little lighter"* (Actual: calm | Predicted: neutral)
* **Insight:** Words like "okay" and "lighter" live on the boundary between `neutral` and `calm`. Human annotators themselves would likely disagree on these labels.
* **Improvement:** For low-confidence boundary cases (confidence was ~0.40 for these), we should utilize the `uncertain_flag` and have the UI prompt the user with a clarifying question: *"You mentioned feeling lighter. Would you say you feel mostly calm, or just neutral?"*

## 4. Unreliable Intensity Tracking
* **Overall Insight:** The intensity predictor performed at roughly 24% accuracy (close to random guessing for 5 classes). 
* **Improvement:** Emotional intensity is incredibly difficult to extract from short text like *"felt better"*. In a real-world product, intensity should likely be a direct UI slider input from the user, rather than a predicted variable, or we should treat it as a regression problem and only trigger high-priority interventions if the predicted value exceeds a certain threshold (e.g., > 3.5).