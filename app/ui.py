import streamlit as st
import pandas as pd
import requests

st.title("ArvyaX Emotional Guidance Demo")
st.markdown("Type a reflection and provide context to get guidance.")

# Sidebar for Contextual Signals
st.sidebar.header("Contextual Signals")
sleep = st.sidebar.slider("Sleep Hours", 0.0, 12.0, 7.0)
energy = st.sidebar.slider("Energy Level", 1, 5, 3)
stress = st.sidebar.slider("Stress Level", 1, 5, 3)
time_of_day = st.sidebar.selectbox("Time of Day", ["morning", "afternoon", "evening", "night"])

# Main Area for Journal Text
journal_text = st.text_area("How are you feeling right now after your session?", height=150)

if st.button("Analyze & Guide"):
    if not journal_text.strip():
        st.warning("Please enter some text.")
    else:
        # Prepare payload for API
        payload = {
            "id": 1,
            "journal_text": journal_text,
            "duration_min": 10.0, # Dummy duration
            "sleep_hours": sleep,
            "energy_level": energy,
            "stress_level": stress,
            "time_of_day": time_of_day
        }
        
        # Hit the local FastAPI
        try:
            response = requests.post("http://127.0.0.1:8000/predict", json=payload)
            result = response.json()
            
            st.success("Analysis Complete!")
            
            # Display Results
            col1, col2, col3 = st.columns(3)
            col1.metric("Predicted State", result.get('predicted_state', 'N/A').title())
            col2.metric("Intensity", f"{result.get('predicted_intensity', 0)} / 5")
            col3.metric("Confidence", f"{result.get('confidence', 0) * 100}%")
            
            st.subheader("Recommended Guidance")
            what = result.get('what_to_do', 'pause').replace('_', ' ').title()
            when = result.get('when_to_do', 'now').replace('_', ' ').title()
            
            st.info(f"**Action:** {what}\n\n**When:** {when}")
            
            # Bonus Conversational Message
            st.write(f"💬 *ArvyaX says:* 'It seems you're feeling {result.get('predicted_state', 'neutral')}. Let's try {what.lower()} {when.lower()}.'")
            
            if result.get('uncertain_flag') == 1:
                st.warning("⚠️ Note: The model is somewhat uncertain about this prediction due to conflicting or ambiguous signals.")
                
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to local API. Make sure `uvicorn app.api:app --reload` is running!")