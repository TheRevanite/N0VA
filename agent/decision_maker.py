import time
from agent.communication import CommunicationAgent

class DecisionMaker:
    def __init__(self, alert_cooldown_seconds=30):
        """
        Initializes the DecisionMaker agent.

        Args:
            alert_cooldown_seconds (int): The minimum time in seconds between alerts.
        """
        self.comm_agent = CommunicationAgent()
        self.last_alert_time = 0
        self.alert_cooldown = alert_cooldown_seconds
        self.current_status = "Normal"

    def decide_and_act(self, status, detection_count):
        """
        Makes a decision based on the current status and triggers alerts
        periodically if an alert-worthy condition persists.
        """
        # First, update the agent's internal understanding of the current state.
        self.current_status = status

        # Now, check if the current state is one that requires an alert.
        if self.current_status != "Normal":
            current_time = time.time()
            
            # Check if the cooldown period has passed since the last alert.
            # This prevents spamming alerts every single frame.
            if (current_time - self.last_alert_time) > self.alert_cooldown:
                print(f"INFO: Alert condition '{self.current_status}' met. Cooldown passed. Sending alert.")
                
                alert_message = self.comm_agent.generate_alert_message(self.current_status, detection_count)
                
                if self.comm_agent.send_alert(alert_message):
                    # Reset the cooldown timer only after a successful alert.
                    self.last_alert_time = current_time

