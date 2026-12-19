import nbformat as nb
book=nb.v4.new_notebook(metadata={'accelerator':'GPU','colab':{'gpuType':'T4'},'kernelspec':{'name':'python3','display_name':'Python 3'}})
book.cells=[nb.v4.new_markdown_cell('# IFMTBench judge pass\nTencent’s unmodified evaluator with a local Qwen3.5-4B judge. Upload the saved IFMTBench-results.zip.'),
nb.v4.new_code_cell("""import os, sys, json, threading, subprocess, zipfile, io
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from google.colab import files
subprocess.check_call([sys.executable,'-m','pip','install','-q','transformers==5.14.1','accelerate','python-dotenv'])
root=Path('/content/ifmt-judge')
if not root.exists():
    subprocess.check_call(['git','clone','https://github.com/Tencent-Hunyuan/Hy-MT2.git',str(root)])
subprocess.check_call(['git','-C',str(root),'checkout','--detach','b3e25e3d3cee691e1ae5e3a52ff2ac9f06d40e0b'])
p=Path('/content/IFMTBench-results.zip')
raw=p.read_bytes() if p.exists() else next(iter(files.upload().values()))
out=Path('/content/ifmt-judged')
out.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
    for name in ['inputs.jsonl','V3.1.jsonl','V4.jsonl']:
        (out/name).write_bytes(archive.read(name))
"""),nb.v4.new_code_cell("""import torch
from transformers import AutoTokenizer, AutoModelForImageTextToText
assert torch.cuda.is_available()
judge='Qwen/Qwen3.5-4B'
tokenizer=AutoTokenizer.from_pretrained(judge)
model=AutoModelForImageTextToText.from_pretrained(judge,dtype=torch.float16,device_map={'':'cuda'}).eval()
print(torch.cuda.get_device_name(), model.config._commit_hash)
class JudgeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        rendered=tokenizer.apply_chat_template(request['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        batch=tokenizer(rendered,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            answer=model.generate(**batch,max_new_tokens=896,do_sample=False,pad_token_id=tokenizer.pad_token_id)
        reply=tokenizer.decode(answer[0,batch.input_ids.shape[1]:],skip_special_tokens=True)
        payload=json.dumps({'choices':[{'message':{'content':reply}}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
    def log_message(self,*args):
        pass
server=ThreadingHTTPServer(('127.0.0.1',8876),JudgeHandler)
threading.Thread(target=server.serve_forever,daemon=True).start()
"""),nb.v4.new_code_cell("""import shutil
env=dict(os.environ,LLM_API_BASE='http://127.0.0.1:8876/v1',LLM_API_KEY='local',LLM_MODEL_NAME=judge,EVAL_MAX_WORKERS='1',EVAL_MAX_RETRIES='1')
for label in ['V3.1','V4']:
    subprocess.check_call([sys.executable,'run_eval.py','--input_data',str(out/'inputs.jsonl'),'--input_response',str(out/(label+'.jsonl')),'--output_dir',str(out/label)],cwd=root/'IFMTBench',env=env)
    print(label,(out/label/'eval_summary.json').read_text())
files.download(shutil.make_archive('/content/IFMTBench-judged','zip',out))
""")]
nb.validate(book)
nb.write(book,'notebooks/archive/LocaleZero-IFMTBench-Judge.ipynb')
