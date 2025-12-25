from autogen import ConversableAgent

# -------------------------------
# LLM Config for Ollama
# -------------------------------
llm_config = {
    "model": "mistral",                   # or "phi3", "llama3"
    "api_base": "http://localhost:11434", # Ollama REST API
    "api_type": "ollama",                 # important: tells Autogen to use Ollama
    "temperature": 0.7,
    "max_tokens": 200
}

# -------------------------------
# Task
# -------------------------------
task = """Write a concise but engaging blogpost about DeepLearning.AI.
Make sure the blogpost is within 100 words.
"""

# -------------------------------
# Agents
# -------------------------------
writer = ConversableAgent(
    name="Writer",
    system_message="You are a writer. Write engaging and concise blogposts (with title). "
                   "Polish your writing based on feedback and return only the final work.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

critic = ConversableAgent(
    name="Critic",
    system_message="You are a critic. Review the writer’s work and provide constructive feedback.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

seo_reviewer = ConversableAgent(
    name="SEO Reviewer",
    system_message="You are an SEO reviewer. Optimize content for search engines. "
                   "Give 3 concise bullet points.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

legal_reviewer = ConversableAgent(
    name="Legal Reviewer",
    system_message="You are a legal reviewer. Ensure content is legally compliant. "
                   "Give 3 concise bullet points.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

ethics_reviewer = ConversableAgent(
    name="Ethics Reviewer",
    system_message="You are an ethics reviewer. Ensure content is ethically sound. "
                   "Give 3 concise bullet points.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

meta_reviewer = ConversableAgent(
    name="Meta Reviewer",
    system_message="You are a meta reviewer. Aggregate feedback from all reviewers "
                   "and give final suggestions.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

# -------------------------------
# Run Workflow
# -------------------------------

# Step 1: Writer creates blogpost
draft = writer.generate_reply(messages=[{"role": "user", "content": task}])
draft_text = draft["content"]   # ✅ extract string
print("\n--- Writer Draft ---\n", draft_text)

# Step 2: Critic reviews
critique = critic.generate_reply(messages=[{"role": "user", "content": draft_text}])
critique_text = critique["content"]
print("\n--- Critic Feedback ---\n", critique_text)

# Step 3: Other reviewers
seo_feedback = seo_reviewer.generate_reply(messages=[{"role": "user", "content": draft_text}])["content"]
legal_feedback = legal_reviewer.generate_reply(messages=[{"role": "user", "content": draft_text}])["content"]
ethics_feedback = ethics_reviewer.generate_reply(messages=[{"role": "user", "content": draft_text}])["content"]

print("\n--- SEO Feedback ---\n", seo_feedback)
print("\n--- Legal Feedback ---\n", legal_feedback)
print("\n--- Ethics Feedback ---\n", ethics_feedback)

# Step 4: Meta reviewer aggregates
meta_summary = meta_reviewer.generate_reply(messages=[{"role": "user", "content": f"""
SEO Reviewer said: {seo_feedback}
Legal Reviewer said: {legal_feedback}
Ethics Reviewer said: {ethics_feedback}
Critic said: {critique_text}
"""}])["content"]

print("\n--- Meta Reviewer Final Suggestion ---\n", meta_summary)