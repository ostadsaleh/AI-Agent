from transformers import pipeline

try:
    from autogen import ConversableAgent  # type: ignore
    _HAS_AUTOGEN = True
except Exception:
    _HAS_AUTOGEN = False

class ConversableAgent:  # fallback if autogen not available
    def __init__(self, name, llm_config, human_input_mode="NEVER"):
        self.name = name
        self.model = llm_config.get("model")

    def generate_reply(self, text: str) -> str:
        # Use the HF text-generation pipeline output format
        out = self.model(text, max_length=200, do_sample=True, num_return_sequences=1)
        if isinstance(out, list) and len(out) > 0 and isinstance(out[0], dict):
            return out[0].get("generated_text", str(out))
        return str(out)

# Load a local model (GPT-2 for demo)
local_llm = pipeline("text-generation", model="gpt2")

# Wrap it in LLM config
llm_config = {"model": local_llm}

# Create an agent (uses autogen's class if available, otherwise fallback above)
if _HAS_AUTOGEN:
    agent = ConversableAgent(
        name="local_chatbot",
        llm_config=llm_config,
        human_input_mode="NEVER",
    )
else:
    agent = ConversableAgent(name="local_chatbot", llm_config=llm_config)

# Test it
reply = agent.generate_reply("Hello, can you explain AI agents?")
print(reply)
