from transformers import pipeline

# Try importing Autogen
try:
    from autogen import ConversableAgent  # type: ignore
    _HAS_AUTOGEN = True
except Exception:
    _HAS_AUTOGEN = False


# -------------------------------
# Fallback ConversableAgent class
# -------------------------------
class ConversableAgent:
    def __init__(self, name, llm_config, system_message="", human_input_mode="NEVER"):
        self.name = name
        self.model = llm_config.get("model")
        self.system_message = system_message

    def generate_reply(self, text: str) -> str:
        prompt = self.system_message + "\n" + text
        out = self.model(prompt, max_length=512, do_sample=True, num_return_sequences=1)
        if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
            return out[0].get("generated_text", str(out))
        return str(out)

    def initiate_chat(self, recipient, message, max_turns=2):
        history = []
        sender = self
        receiver = recipient
        text = message

        for _ in range(max_turns):
            reply = sender.generate_reply(text)
            history.append((sender.name, reply))

            # swap roles
            text = reply
            sender, receiver = receiver, sender

        return history


# -------------------------------
# Load local Mistral model
# -------------------------------
local_llm = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.2",
    device_map="auto",
    torch_dtype="auto"
)
llm_config = {"model": local_llm}


# -------------------------------
# Create agents
# -------------------------------
cathy = ConversableAgent(
    name="cathy",
    system_message="Your name is Cathy and you are a stand-up comedian.",
    llm_config=llm_config,
)

joe = ConversableAgent(
    name="joe",
    system_message=(
        "Your name is Joe and you are a stand-up comedian. "
        "Start the next joke from the punchline of the previous joke."
    ),
    llm_config=llm_config,
)


# -------------------------------
# Run multi-agent conversation
# -------------------------------
chat_result = joe.initiate_chat(
    recipient=cathy,
    message="I'm Joe. Cathy, let's keep the jokes rolling.",
    max_turns=2,
)

for speaker, text in chat_result:
    print(f"{speaker}: {text}\n")