from pathlib import Path
import io,tarfile,zipfile,zstandard,json,hashlib
p=next((Path.home()/'Downloads').glob('*c4ba60ad.tgz'))
with tarfile.open(fileobj=io.BytesIO(zstandard.ZstdDecompressor().stream_reader(p.open('rb')).read())) as f:
 get=lambda n:f.extractfile('./'+n).read()
 cfg=json.loads(get('adapter_config.json')); t=json.loads(get('trainer_state.json'))
 print(t['epoch'],t['global_step'],t['log_history'][-1],cfg['r'],cfg['lora_alpha'],cfg['lora_dropout'])
 assert t['epoch']==3 and cfg['r']==16 and cfg['lora_alpha']==32
 Path('reports/v31/trainer_state.json').write_bytes(get('trainer_state.json'))
 with zipfile.ZipFile('LocaleZero-V3.1.zip','w') as z:
  for n in ['adapter_model.safetensors','adapter_config.json']:z.writestr(n,get(n))
