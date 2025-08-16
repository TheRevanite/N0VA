import os
import ollama
import requests

class CommunicationAgent:
    def __init__(self):
        """
        Initializes the CommunicationAgent.
        It checks for an Ollama connection and a Discord webhook URL.
        """
        # --- Ollama Client Setup ---
        # Modify this implementation if using a different LLM service or APIs.
        try:
            self.llm_client = ollama.Client()
            self.llm_client.list() 
            print("SUCCESS: Communication Agent initialized with local Ollama service.")
        except Exception as e:
            print("WARNING: Could not connect to local Ollama service. LLM will not be used.")
            print(f"ERROR: {e}")
            self.llm_client = None
        
        # --- Discord Webhook Setup ---
        # Modify this implementation if using a different alert system.
        self.discord_webhook_url = os.environ.get("DISCORD_WEBHOOK_URL")
        if not self.discord_webhook_url:
            print("WARNING: DISCORD_WEBHOOK_URL not found. Alerts will only be printed to the console.")
        else:
            print("SUCCESS: Discord webhook URL found. Alerts will be sent to Discord.")


    def generate_alert_message(self, status, detection_count):
        """
        Generates a human-readable alert message using a local LLM via Ollama.
        Falls back to a formatted string if the service is unavailable.
        """
        if not self.llm_client:
            return self._fallback_message_generator(status, detection_count)
        
        # Improve the prompt if necessary; this is just a basic template. 
        # Consider adding more context or examples.
        system_prompt = (
            "You are N0VA, an AI traffic analysis assistant. Your role is to generate a concise, "
            "professional alert message for traffic operators. Provide a brief summary, state the "
            "object count, and suggest a clear, actionable recommendation. Format the output cleanly "
            "using Discord markdown (e.g., **bold**, *italics*)."
        )
        # Compose the user prompt for the LLM, providing the current traffic status and detection count.
        user_prompt = (
            f"Generate a high-priority alert for a traffic status of '{status}' with "
            f"{detection_count} vehicles/pedestrians detected."
        )

        try:
            print("INFO: Generating alert message via local LLM (Ollama)...")
            response = self.llm_client.chat(
                model='llama3:8b',
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt},
                ]
            )
            return response['message']['content'].strip()
        
        except Exception as e:
            print(f"ERROR: Ollama API call failed: {e}")
            print("INFO: Reverting to fallback message generator.")
            return self._fallback_message_generator(status, detection_count)

    def _fallback_message_generator(self, status, detection_count):
        """
        A local, rule-based message generator that is used when the LLM is unavailable.
        """
        if status == "Congested":
            recommendation = "Consider dispatching traffic personnel or updating digital signages."
            message = (f"**High Priority Alert: Traffic Congestion Detected**\n"
                       f"**Status:** {status}\n"
                       f"**Object Count:** {detection_count}\n"
                       f"**Recommendation:** {recommendation}")
        else:
            message = ""
        return message

    def send_alert(self, message):
        """
        Sends the generated message to the console and to a Discord webhook if configured.
        """
        if not message:
            return False

        # --- Print to Console (for local logging/debugging) ---
       # print("\n--- SENDING ALERT ---")
       # print(message)
       # print("--- ALERT SENT ---\n")

        # --- Send to Discord Webhook ---
        if self.discord_webhook_url:
            payload = {"content": message}
            try:
                response = requests.post(self.discord_webhook_url, json=payload)
                response.raise_for_status() # Raises an exception for bad responses (4xx or 5xx)
                print("INFO: Alert successfully sent to Discord.")
            except requests.exceptions.RequestException as e:
                print(f"ERROR: Failed to send alert to Discord: {e}")
        
        return True