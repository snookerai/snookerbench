"""Query an OpenAI-compatible chat endpoint on the test split and save raw responses.

    export SNOOKERBENCH_API_KEY=...
    python -m snookerbench.eval.predict --images /data/snookerbench/test \
        --base-url https://api.example.com/v1 --model my-vlm --output runs/my-vlm.jsonl

Resumable: ids already in --output are skipped. Each line is
{"id", "response", "model", "finish_reason"}; score it with snookerbench.eval.score.
A local vLLM server (``vllm serve``) exposes the same API for open models.
"""
import argparse
import base64
import json
import os
import time
import urllib.request
from pathlib import Path

from snookerbench.eval.protocol import make_prompt

DATA = Path(__file__).resolve().parents[2] / 'data/test'


def request(base_url, key, body, timeout):
    req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images', type=Path, required=True, help='folder holding the manifest image paths')
    p.add_argument('--manifest', type=Path, default=DATA / 'manifest.jsonl')
    p.add_argument('--base-url', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--max-tokens', type=int, default=16384)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--timeout', type=float, default=600)
    p.add_argument('--retries', type=int, default=3)
    args = p.parse_args()
    key = os.environ.get('SNOOKERBENCH_API_KEY', 'EMPTY')
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    done = set()
    if args.output.exists():
        done = {json.loads(line)['id'] for line in args.output.read_text().splitlines() if line.strip()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a') as out:
        for row in rows:
            if row['id'] in done:
                continue
            image = base64.b64encode((args.images / row['image']).read_bytes()).decode()
            body = dict(model=args.model, max_tokens=args.max_tokens, temperature=args.temperature,
                        messages=[dict(role='user', content=[
                            dict(type='image_url', image_url=dict(url='data:image/jpeg;base64,' + image)),
                            dict(type='text', text=make_prompt(row['target_colour']))])])
            for attempt in range(args.retries):
                try:
                    reply = request(args.base_url, key, body, args.timeout)
                    break
                except Exception as exc:  # network errors are retried, then recorded
                    if attempt == args.retries - 1:
                        reply = dict(error=repr(exc))
                    time.sleep(2 ** attempt)
            choice = (reply.get('choices') or [{}])[0]
            out.write(json.dumps(dict(id=row['id'], response=(choice.get('message') or {}).get('content'),
                                      model=reply.get('model'), finish_reason=choice.get('finish_reason'),
                                      error=reply.get('error'))) + '\n')
            out.flush()


if __name__ == '__main__':
    main()
