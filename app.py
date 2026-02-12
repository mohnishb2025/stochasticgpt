from openai import OpenAI

client = OpenAI(
  base_url = "https://integrate.api.nvidia.com/v1",
  api_key = "REMOVED_NVIDIA_API_KEY"
)

completion = client.chat.completions.create(
  model="meta/llama-3.1-405b-instruct",
  messages=[{"role":"user","content":"This GPT is built on the instruction material for IND ENG 173: Introduction to Stochastic Process class at UC Berkeley. Please explain the answers to the questions in a detailed step-by-step format.  Also, please explain the answers like a student who is in college and taking a class about stochastic processes."}],
  temperature=0.2,
  top_p=0.7,
  max_tokens=1024,
  stream=True
)

for chunk in completion:
  if chunk.choices[0].delta.content is not None:
    print(chunk.choices[0].delta.content, end="")

