from autogen import ConversableAgent
import random

# -------------------------------
# LLM Config for Ollama
# -------------------------------
llm_config = {
    "model": "mistral",                   # or "phi3", "llama3"
    "api_base": "http://localhost:11434", # Ollama REST API
    "api_type": "ollama",
    "temperature": 0.7,
    "max_tokens": 60
}

# -------------------------------
# Agents
# -------------------------------
cathy = ConversableAgent(
    name="Cathy",
    system_message=(
        "You are Cathy, a stand-up comedian. "
        "Reply with a witty comeback (1–2 sentences max). "
        "Build directly on Joe’s last punchline. "
        "Only say 'The End' if you truly want to finish the act."
    ),
    llm_config=llm_config,
    human_input_mode="NEVER"
)

joe = ConversableAgent(
    name="Joe",
    system_message=(
        "You are Joe, a stand-up comedian. "
        "Reply with a punchline (1–2 sentences max). "
        "Always riff on Cathy’s last joke. "
        "Only say 'The End' if you truly want to finish the act."
    ),
    llm_config=llm_config,
    human_input_mode="NEVER"
)

# -------------------------------
# Run rapid-fire comedy duo
# -------------------------------
def run_comedy_duo():
    chat_result = joe.initiate_chat(
        recipient=cathy,
        message="Let's start the punchline battle!",
        max_turns=4,  # safety cap
        is_termination_msg=lambda msg: "the end" in msg.get("content", "").lower()
    )

    # Random chance to end the act (10%) if not already ended
    for turn in chat_result.chat_history:
        print(f"{turn['role']}: {turn['content']}\n")
        if random.random() < 0.1:  # 10% chance per turn
            print("🎤 The comedians decided to wrap it up naturally. The End.\n")
            break

run_comedy_duo()