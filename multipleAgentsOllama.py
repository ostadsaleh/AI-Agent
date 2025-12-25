from ollama import Client

client = Client()

class LocalOllamaAgent:
    def __init__(self, name, model, system_message=""):
        self.name = name
        self.model = model
        self.system_message = system_message

    def generate_reply(self, text):
        # Combine system message with user text
        prompt = self.system_message + "\n" + text
        response = client.chat(model=self.model, messages=[
            {"role": "user", "content": prompt}
        ])
        return response['message']['content']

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
# Create agents using Ollama Mistral
# -------------------------------
cathy = LocalOllamaAgent(
    name="cathy",
    model="mistral",
    system_message="Your name is Cathy and you are a stand-up comedian."
)

joe = LocalOllamaAgent(
    name="joe",
    model="mistral",
    system_message=(
        "Your name is Joe and you are a stand-up comedian. "
        "Start the next joke from the punchline of the previous joke."
    )
)

# -------------------------------
# Run multi-agent conversation
# -------------------------------
chat_result = joe.initiate_chat(
    recipient=cathy,
    message="I'm Joe. Cathy, let's keep the jokes rolling.",
    max_turns=3,
)

for speaker, text in chat_result:
    print(f"{speaker}: {text}\n")