#!/usr/bin/env python3
"""Offline OpenAI-compatible chat-completions endpoint for a local Qwen3.5-35B-A3B judge."""
import argparse
import importlib.util
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--port', type=int, default=8877)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--max-new-tokens', type=int, default=256)
    ap.add_argument('--max-wait', type=float, default=0.15)
    ap.add_argument('--timeout', type=float, default=1800.0)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--name', default='Qwen3.5-35B-A3B')
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoTokenizer

    assert torch.cuda.is_available(), 'CUDA is not available'
    print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__,
          '| transformers', transformers.__version__, flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print('enable_thinking in template:',
          'enable_thinking' in (getattr(tok, 'chat_template', '') or ''), flush=True)
    print('loading', args.model, '(bfloat16, local only)...', flush=True)

    load_kwargs = dict(dtype=torch.bfloat16, local_files_only=True)
    model = None
    last_err = None
    for cls_name in ('AutoModelForImageTextToText', 'AutoModelForCausalLM'):
        try:
            cls = getattr(transformers, cls_name)
            if importlib.util.find_spec('accelerate') is not None:
                try:
                    model = cls.from_pretrained(args.model, device_map={'': 'cuda'}, **load_kwargs)
                except Exception as e1:
                    print(f'{cls_name} device_map failed ({type(e1).__name__}); retrying default', flush=True)
                    torch.cuda.empty_cache()
                    model = cls.from_pretrained(args.model, **load_kwargs).to('cuda')
            else:
                model = cls.from_pretrained(args.model, **load_kwargs).to('cuda')
            break
        except Exception as e:
            last_err = e
            model = None
            print(f'{cls_name} failed: {type(e).__name__}: {e}', flush=True)
            torch.cuda.empty_cache()
    if model is None:
        raise RuntimeError(f'could not load model: {last_err}')
    model.eval()
    print(f'loaded in {time.time() - t0:.0f}s | GPU allocated {torch.cuda.memory_allocated() / 2**30:.1f} GiB'
          f' | free {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB', flush=True)

    def render(messages):
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate_texts(prompts, max_new):
        enc = tok(prompts, return_tensors='pt', padding=True, truncation=False, add_special_tokens=False)
        enc = {k: v.to('cuda') for k, v in enc.items() if k in ('input_ids', 'attention_mask')}
        in_len = enc['input_ids'].shape[1]
        with torch.inference_mode():
            out = model.generate(**enc, do_sample=False, max_new_tokens=max_new,
                                 use_cache=True, pad_token_id=tok.pad_token_id)
        gen = out[:, in_len:]
        return tok.batch_decode(gen, skip_special_tokens=True), int(enc['attention_mask'].sum().item()), int(gen.numel())

    def gen_split(prompts, max_new):
        try:
            return generate_texts(prompts, max_new)
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            if len(prompts) == 1:
                raise
            mid = len(prompts) // 2
            print(f'[judge] OOM batch {len(prompts)} -> split {mid}+{len(prompts) - mid}', flush=True)
            a = gen_split(prompts[:mid], max_new)
            b = gen_split(prompts[mid:], max_new)
            return a[0] + b[0], a[1] + b[1], a[2] + b[2]

    pending = queue.Queue()
    cache = {}
    cache_lock = threading.Lock()
    stats_lock = threading.Lock()
    stats = {'batches': 0, 'calls': 0, 'cache_hits': 0, 'in_tokens': 0, 'out_tokens': 0, 'start': time.time()}

    def worker():
        while True:
            first = pending.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + args.max_wait
            while len(batch) < args.batch_size:
                try:
                    batch.append(pending.get_nowait())
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.005)
            groups = {}
            for job in batch:
                groups.setdefault(job['key'], []).append(job)
            keys = list(groups)
            prompts = [render(groups[k][0]['messages']) for k in keys]
            max_new = max(groups[k][0]['max_new'] for k in keys)
            t1 = time.time()
            try:
                texts, in_tok, out_tok = gen_split(prompts, max_new)
                for k, text in zip(keys, texts):
                    text = (text or '').strip()
                    with cache_lock:
                        cache[k] = text
                    for job in groups[k]:
                        job['result'] = text
                        job['event'].set()
                with stats_lock:
                    stats['batches'] += 1
                    stats['calls'] += len(batch)
                    stats['in_tokens'] += in_tok
                    stats['out_tokens'] += out_tok
                    snap = dict(stats)
                    hits = stats['cache_hits']
                dt = time.time() - t1
                if snap['batches'] % args.log_every == 0 or dt > 5:
                    el = max(time.time() - snap['start'], 1e-6)
                    print(f"[judge] batches={snap['batches']} calls={snap['calls']} cache_hits={hits} "
                          f"in={snap['in_tokens'] / 1000:.1f}k out={snap['out_tokens']} "
                          f"tok/s_in={snap['in_tokens'] / el / 1000:.1f}k tok/s_out={snap['out_tokens'] / el:.0f} "
                          f"last_batch={len(batch)} in {dt:.1f}s queued={pending.qsize()}", flush=True)
            except Exception as exc:
                print(f'[judge] BATCH FAILED: {type(exc).__name__}: {exc}', flush=True)
                for job in batch:
                    job['error'] = f'{type(exc).__name__}: {exc}'
                    job['event'].set()

    threading.Thread(target=worker, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, fmt, *a):
            pass

        def _send(self, code, obj):
            try:
                body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception:
                pass

        def do_GET(self):
            self._send(200, {'status': 'ok', 'model': args.name, 'batches': stats['batches']})

        def do_POST(self):
            try:
                n = int(self.headers.get('Content-Length') or 0)
                req = json.loads(self.rfile.read(n) or b'{}')
                messages = req.get('messages') or []
                if not messages:
                    raise ValueError('messages must be a non-empty list')
                key = json.dumps(messages, ensure_ascii=False, sort_keys=True)
                with cache_lock:
                    hit = key in cache
                    text = cache.get(key)
                if hit:
                    with stats_lock:
                        stats['cache_hits'] += 1
                else:
                    mt = int(req.get('max_tokens') or args.max_new_tokens)
                    job = {'messages': messages, 'key': key,
                           'max_new': max(1, min(mt, args.max_new_tokens)), 'event': threading.Event()}
                    pending.put(job)
                    if not job['event'].wait(args.timeout):
                        raise TimeoutError('judge server timeout')
                    if job.get('error'):
                        raise RuntimeError(job['error'])
                    text = job['result']
                self._send(200, {
                    'id': 'chatcmpl-local',
                    'object': 'chat.completion',
                    'model': args.name,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text, 'reasoning_content': ''}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
                })
            except Exception as exc:
                print(f'[judge] HTTP error: {type(exc).__name__}: {exc}', flush=True)
                self._send(500, {'error': {'message': f'{type(exc).__name__}: {exc}'}})

    httpd = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    httpd.daemon_threads = True
    print(f'judge server ready: http://127.0.0.1:{args.port}/v1 | batch={args.batch_size} max_new={args.max_new_tokens}', flush=True)
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        pending.put(None)
        httpd.server_close()


if __name__ == '__main__':
    main()
