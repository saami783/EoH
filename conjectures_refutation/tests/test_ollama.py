import ollama

response = ollama.chat(
    model="qwen4-35b:ud-q4_k_m",
    # model="qwen-python-dpo:7b-q8_0",
    messages=[
        {
            "role": "user",
            "content": "Write a Python function to check if a number is prime."
        }
    ]
)

print(response.message.content)
