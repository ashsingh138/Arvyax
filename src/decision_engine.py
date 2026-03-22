class DecisionEngine:
    def __init__(self):
        pass

    def decide(self, predicted_state, intensity, stress, energy, time_of_day):
        """
        Part 3: Decision Engine logic.
        This uses a rule-based approach for interpretable and meaningful guidance.
        """
        what_to_do = "pause"
        when_to_do = "now"

        # Logic for "What to do"
        if predicted_state in ['anxious', 'overwhelmed'] and stress > 3:
            what_to_do = "box_breathing" if intensity >= 4 else "grounding"
        elif predicted_state == 'tired' and energy < 3:
            what_to_do = "rest" if time_of_day == 'evening' else "light_planning"
        elif predicted_state == 'focused' and energy > 3:
            what_to_do = "deep_work"
        elif predicted_state == 'sad' or stress > 4:
            what_to_do = "journaling"
            
        # Logic for "When to do it"
        if intensity >= 4 and stress >= 4:
            when_to_do = "now" # High priority intervention
        elif what_to_do == "deep_work":
            when_to_do = "within_15_min"
        elif what_to_do == "rest" and time_of_day == 'morning':
            when_to_do = "tonight"
        elif what_to_do == "journaling":
            when_to_do = "later_today"

        return what_to_do, when_to_do

    def generate_supportive_message(self, state, what, when):
        """Bonus: Generates a lightweight human-like response without an LLM."""
        return f"It seems you're feeling a bit {state}. Let's try some {what.replace('_', ' ')} {when.replace('_', ' ')}."