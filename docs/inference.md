# Run LocaleZero V5

Install a CUDA-compatible PyTorch build for your GPU first. Use Python 3.10 or newer and run from the repository root.

```bash
pip install -r requirements.txt
```

```python
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

base_id = "Qwen/Qwen3.5-2B"
adapter = "dme5245/localezero-2b"  # V5 at repo root; V3.1 at v3.1/; V4 at v4/

tok = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForImageTextToText.from_pretrained(base_id, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, adapter)

messages = [{"role": "user", "content": (
    "Translate the following UI string from English to Hindi.\n"
    "Context: A saved-items button in a sidebar.\n"
    "Glossary: translate 'Favorites' as 'पसंद'.\n"
    "Source: Favorites"
)}]

text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, do_sample=False, max_new_tokens=256)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
