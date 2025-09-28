import os
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load small model (CPU-friendly)
model_name = "distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Chat function
def chat(user_message, history=[]):
    # Join conversation history
    chat_input = ""
    for u, r in history:
        chat_input += f"User: {u}\nBot: {r}\n"
    chat_input += f"User: {user_message}\nBot:"

    inputs = tokenizer.encode(chat_input, return_tensors="pt")
    outputs = model.generate(inputs, max_length=100, pad_token_id=tokenizer.eos_token_id)
    reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract only bot's latest reply
    reply = reply.split("Bot:")[-1].strip()
    
    history.append((user_message, reply))
    return history, history

# Gradio Interface
iface = gr.Interface(
    fn=chat,
    inputs=["text", "state"],
    outputs=["chatbot", "state"],
    live=True
)

# Use Railway port
iface.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
