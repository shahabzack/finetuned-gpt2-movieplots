import streamlit as st
from transformers import GPT2LMHeadModel, GPT2Tokenizer, logging
import torch
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")
logging.set_verbosity_error()

# Load your fine-tuned model
model_path = "./my_finetuned_gpt2"  # Path to your downloaded folder
model = GPT2LMHeadModel.from_pretrained(model_path)
tokenizer = GPT2Tokenizer.from_pretrained(model_path)

# Set device (GPU if available)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)


# Generate function
def generate_text(prompt, max_length=150):
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(model.device)

    bad_words = ["suicide", "kill myself", "kidnap", "gunshot",'sex']
    bad_words_ids = [tokenizer.encode(word) for word in bad_words]

    output = model.generate(
        input_ids,
        max_length=max_length,
        temperature=0.6,
        top_k=40,
        top_p=0.75,
        no_repeat_ngram_size=2,
        repetition_penalty=1.5,
        bad_words_ids=bad_words_ids,  # Blocks harmful phrases
        num_beams=2,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

    # Ensure complete sentence
    if not generated_text.endswith(('.', '!', '?')):
        last_punct = max(
            generated_text.rfind('.'),
            generated_text.rfind('!'),
            generated_text.rfind('?')
        )
        if last_punct != -1:
            generated_text = generated_text[:last_punct + 1]

    return generated_text

# Streamlit UI
st.set_page_config(page_title="Movie Plot Generator", layout="centered")

st.title("🎬 Movie Plot Generator")
st.markdown("Fine-tuned GPT-2 to generate creative movie plots from prompts.")

# Input box
prompt = st.text_area("Enter a plot prompt:", "In a world where dreams can be stolen,")

max_len = st.slider("Max Length", 50, 300, 100)

if st.button("Generate"):
    with st.spinner("Generating..."):
        result = generate_text(prompt, max_length=max_len)
        st.success("Here's your generated movie plot:")
        st.write(result)