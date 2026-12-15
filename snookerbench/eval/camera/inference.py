"""Auditable per-clip inference with explicitly authorized, bounded retries."""
import argparse
import base64
import copy
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener

try:
    from .dataset import LABELS, FRACTIONS, CONTEXT_IDS, now, read_json, atomic_json, sha256, verify_dataset
    from .metrics import score
except ImportError:
    from dataset import LABELS, FRACTIONS, CONTEXT_IDS, now, read_json, atomic_json, sha256, verify_dataset
    from metrics import score


class InvalidOutputError(ValueError):
    """A known provider returned an unusable answer for one clip."""


class FatalInferenceError(ValueError):
    """The credentials, model identity, or frozen input needs attention."""


ATTEMPT_LOCK = threading.RLock()


def fatal_provider_error(body):
    try:
        error = json.loads(body).get("error", {})
    except (ValueError, AttributeError):
        return False
    if not isinstance(error, dict):
        return False
    codes = {str(error.get(k, "")).lower() for k in ["code", "type"]}
    return bool(codes & {"invalid_api_key", "authentication_error", "invalid_api_key_error", "permission_denied",
                        "insufficient_quota", "quota_exceeded", "insufficient_balance", "model_not_found", "invalid_model",
                        "convert_request_failed"})


def validate_prediction(value):
    if not isinstance(value, dict) or set(value) != {"label", "uncertain", "mixed_view", "evidence"}:
        raise ValueError("prediction requires exactly label, uncertain, mixed_view, evidence")
    if value["label"] not in {r["key"] for r in LABELS}:
        raise ValueError("invalid seven-class label")
    if type(value["uncertain"]) is not bool or type(value["mixed_view"]) is not bool:
        raise ValueError("uncertain and mixed_view must be booleans")
    if not isinstance(value["evidence"], str) or not 1 <= len(value["evidence"].strip()) <= 1000:
        raise ValueError("visible evidence is required")
    return value


def parse_response(body):
    text = body.decode("utf-8") if isinstance(body, bytes) else body
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = None
        for block in re.split(r"\r?\n\r?\n", text):
            parts = [line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")]
            if not parts or parts == ["[DONE]"]:
                continue
            item = json.loads("\n".join(parts))
            if item.get("type") == "response.completed":
                result = item["response"]
            if item.get("type") in {"response.failed", "response.incomplete", "error"}:
                raise ValueError("provider reported an unsuccessful response")
        if result is None:
            raise ValueError("SSE response has no completed response event")
    if result.get("error") or result.get("status", "completed") != "completed":
        raise ValueError("response did not complete successfully")
    return result


def prediction_text(response):
    if response.get("type") == "message":
        if response.get("stop_reason") != "end_turn":
            raise ValueError("unfinished native Messages classification")
        return "".join(part["text"] for part in response.get("content", []) if part.get("type") == "text").strip()
    if response.get("choices"):
        return response["choices"][0]["message"]["content"].strip()
    texts = [part["text"] for message in response.get("output", []) if message.get("type") == "message"
             for part in message.get("content", []) if part.get("type") == "output_text"]
    if not texts:
        raise ValueError("response contains no output text")
    return "".join(texts).strip()


def parse_prediction_text(text):
    """Use the same deterministic JSON recovery for every model and protocol.

    A prose prefix is a format violation, not a missing classification. Recover
    only one complete validated object at the end; ambiguous or partial outputs
    remain failures. Never infer or repair a label, boolean, or evidence string.
    """
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL | re.IGNORECASE)
    try:
        return json.loads(fenced.group(1) if fenced else text), "fenced_json" if fenced else "strict_json"
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    candidates = []
    for match in re.finditer(r"\{", text):
        try:
            value, end = decoder.raw_decode(text, match.start())
            validate_prediction(value)
        except (ValueError, TypeError):
            continue
        candidates.append((match.start(), end, value))
    if len(candidates) != 1:
        raise ValueError("output must contain one unambiguous complete classification JSON object")
    start, end, value = candidates[0]
    suffix = text[end:].strip()
    if suffix and not (suffix == "```" and re.search(r"```(?:json)?\s*$", text[:start], re.IGNORECASE)):
        raise ValueError("classification JSON must be terminal")
    return value, "recovered_terminal_json"


def extract_prediction(response):
    return parse_prediction_text(prediction_text(response))[0]


def redact(payload):
    result = copy.deepcopy(payload)
    for message in result.get("input", result.get("messages", [])):
        for part in message.get("content", []):
            if part.get("type") in {"input_image", "image_url"}:
                image = part.pop("image_url")
                if isinstance(image, dict):
                    image = image["url"]
                part["image_sha256"] = hashlib.sha256(base64.b64decode(image.split(",", 1)[1])).hexdigest()
            elif part.get("type") == "image" and part.get("source", {}).get("type") == "base64":
                data = part["source"].pop("data")
                part["image_sha256"] = hashlib.sha256(base64.b64decode(data)).hexdigest()
    return result


def chat_payload(payload):
    messages = []
    for message in payload["input"]:
        parts = []
        for part in message["content"]:
            if part["type"] == "input_text":
                parts.append({"type": "text", "text": part["text"]})
            else:
                parts.append({"type": "image_url", "image_url": {"url": part["image_url"], "detail": "high"}})
        messages.append({"role": message["role"], "content": parts})
    result = dict(model=payload["model"], messages=messages, stream=False, max_tokens=4096,
                  reasoning_effort="medium", response_format={"type": "json_object"})
    if payload["model"].startswith("deepseek"):
        result.update(thinking={"type": "enabled"}, reasoning_effort="high")
    return result


def messages_payload(payload):
    """Translate the same ordered text and image bytes to Claude's native API."""
    messages = []
    for message in payload["input"]:
        parts = []
        for part in message["content"]:
            if part["type"] == "input_text":
                parts.append({"type": "text", "text": part["text"]})
            elif part["type"] == "input_image":
                prefix, data = part["image_url"].split(",", 1)
                if prefix != "data:image/jpeg;base64":
                    raise ValueError("frozen JPEG input required for native Messages")
                parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
            else:
                raise ValueError("unsupported frozen input part")
        messages.append({"role": message["role"], "content": parts})
    return dict(model=payload["model"], messages=messages, stream=False,
                max_tokens=payload.get("max_output_tokens", 4096),
                output_config={"effort": payload.get("reasoning", {}).get("effort", "medium")})


def pilot_ids(records, per_class=5):
    if type(per_class) is not int or per_class < 1:
        raise ValueError("pilot examples per class must be positive")
    selected = []
    for label in LABELS:
        eligible = sorted((r for r in records if r["split"] == "development" and r["truth_label"] == label["key"]),
                          key=lambda r: r["start"])
        if len(eligible) < per_class:
            raise ValueError(f"not enough development examples for pilot: {label['key']}")
        indices = [len(eligible) // 2] if per_class == 1 else [round(i * (len(eligible) - 1) / (per_class - 1)) for i in range(per_class)]
        selected.extend(eligible[i]["id"] for i in indices)
    return selected


class NoProviderRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def open_provider(request, timeout):
    return build_opener(NoProviderRedirects()).open(request, timeout=timeout)


def normalize_usage(usage):
    usage = usage if isinstance(usage, dict) else {}
    def tokens(value):
        if type(value) is int:
            return max(0, value)
        if type(value) is float and value >= 0 and value.is_integer():
            return int(value)
        if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) < 30:
            return int(value)
        return 0
    result = dict(usage)
    result["input_tokens"] = tokens(usage.get("input_tokens")) or tokens(usage.get("prompt_tokens"))
    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        # Native Anthropic input_tokens excludes both cache categories. Keep the
        # original count so normalizing an already saved receipt is idempotent.
        result["uncached_input_tokens"] = tokens(usage.get("uncached_input_tokens", usage.get("input_tokens")))
        result["input_tokens"] = (result["uncached_input_tokens"] + tokens(usage.get("cache_read_input_tokens"))
                                  + tokens(usage.get("cache_creation_input_tokens")))
    result["output_tokens"] = tokens(usage.get("output_tokens")) or tokens(usage.get("completion_tokens"))
    result["total_tokens"] = tokens(usage.get("total_tokens")) or result["input_tokens"] + result["output_tokens"]
    return result


@contextmanager
def claim_run(root, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id):
        raise ValueError("invalid run ID")
    directory = Path(root) / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".execution.lock"
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ValueError("execution lock exists; verify worker PID before resuming") from error
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(dict(pid=os.getpid(), started_at=now()), stream)
        yield directory
    finally:
        lock.unlink(missing_ok=True)


def attempt_state(directory):
    directory = Path(directory)
    if (directory / "prediction.json").exists():
        validate_prediction(read_json(directory / "prediction.json"))
        return "complete"
    if (directory / "request.json").exists():
        return "unresolved"
    return "pending"


def load_settings(path, model=None):
    values = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    endpoint = values.get("ENDPOINT", "https://mixapis.com/v1").rstrip("/")
    catalog=Path(path).parent/'models.json'
    if model and catalog.exists():
        match=next((c for c in read_json(catalog).values() if c['model']==model),None)
        if match:
            values['API_KEY']=values[match['credential']]
            endpoint=match['endpoint'].removesuffix('/chat/completions').removesuffix('/messages').removesuffix('/responses')
    parsed = urlsplit(endpoint)
    if parsed.scheme != "https" or parsed.hostname not in {"mixapis.com", "www.dmxapi.cn"} or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("use the credential-free authorized MixAPIs or DMXAPI HTTPS endpoint")
    if not values.get("API_KEY"):
        raise ValueError("missing API_KEY")
    return dict(endpoint=endpoint.removesuffix("/responses") + "/responses", api_key=values["API_KEY"])


def load_inputs(root):
    root = Path(root)
    verify_dataset(root)
    receipt = read_json(root / "dataset/inputs.json")
    if (sha256(root / "dataset/freeze.json") != receipt["dataset_freeze_sha256"]
            or sha256(root / "dataset/frame_manifest.json") != receipt["frame_manifest_sha256"]):
        raise ValueError("frozen inference input manifest changed")
    frames = read_json(root / "dataset/frame_manifest.json")
    for row in frames.values():
        if len(row["frames"]) != 5:
            raise ValueError("exactly five target frames required")
        for frame in row["frames"]:
            path = (root / frame["path"]).resolve(strict=True)
            if not path.is_relative_to((root / "frames").resolve()) or sha256(path) != frame["sha256"]:
                raise ValueError("frozen image changed")
    return frames


def _image(root, frame):
    path = Path(root) / frame["path"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != frame["sha256"]:
        raise ValueError("image changed after run preparation")
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(data).decode(), "detail": "high"}


def make_payload(root, row, records, frames, prompt, model):
    by_id = {r["id"]: r for r in records}
    content = [{"type": "input_text", "text": prompt}]
    for number, sid in enumerate(CONTEXT_IDS, 1):
        example = by_id[sid]
        content.append({"type": "input_text", "text": f"CONTEXT example-{number:02d}: {example['truth_label']}"})
        content.append(_image(root, frames[sid]["frames"][2]))
    content.append({"type": "input_text", "text": "TARGET: one video clip. Classify only the following five chronological frames."})
    for frame in frames[row["id"]]["frames"]:
        content.append({"type": "input_text", "text": f"TARGET frame at {round(100 * frame['fraction'])}% of this clip"})
        content.append(_image(root, frame))
    return dict(model=model, store=False, stream=False, reasoning={"effort": "medium"},
                max_output_tokens=4096, input=[{"role": "user", "content": content}])


def prepare_run(root, run_id, model, endpoint, frames, selection=None, allowed_reported_models=None):
    root = Path(root)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", run_id):
        raise ValueError("invalid run ID")
    directory = root / "runs" / run_id
    template = Path(__file__).with_name("prompt.txt").read_text()
    identity = dict(model=model, endpoint=endpoint, reasoning_effort="high" if model.startswith("deepseek") else "medium", frame_fractions=FRACTIONS,
        input_manifest_sha256=sha256(root / "dataset/inputs.json"),
        prompt_sha256=hashlib.sha256(template.encode()).hexdigest(), context_ids=CONTEXT_IDS,
        selection=selection, allowed_reported_models=allowed_reported_models or [model])
    if (directory / "run.json").exists():
        existing = read_json(directory / "run.json")
        if existing["identity"] != identity or (directory / "prompt.txt").read_text() != template:
            raise ValueError("run inputs, model, or prompt changed; create a new run ID")
        return directory, existing
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "prompt.txt").write_text(template)
    config = dict(run_id=run_id, created_at=now(), identity=identity,
                  code_sha256={name: sha256(Path(__file__).with_name(name)) for name in ["inference.py", "dataset.py", "metrics.py"]})
    atomic_json(directory / "run.json", config)
    return directory, config


def predict_one(root, directory, row, records, frames, prompt, settings, model, allowed_reported_models):
    target = directory / "clips" / row["id"]
    target.mkdir(parents=True, exist_ok=True)
    state = attempt_state(target)
    if state == "complete":
        return read_json(target / "prediction.json")
    if state == "unresolved":
        raise ValueError(f"unresolved paid request; inspect before retrying: {row['id']}")
    payload = make_payload(root, row, records, frames, prompt, model)
    if settings["endpoint"].endswith("/chat/completions"):
        payload = chat_payload(payload)
    elif settings["endpoint"].endswith("/messages"):
        payload = messages_payload(payload)
    public = redact(payload)
    public.update(clip_id=row["id"], started_at=now())
    atomic_json(target / "request.json", public)
    headers = {"Authorization": "Bearer " + settings["api_key"], "Content-Type": "application/json",
               "User-Agent": "snooker-benchmark/1.0"}
    if settings["endpoint"].endswith("/messages"):
        headers.update({"x-api-key": settings["api_key"], "anthropic-version": "2023-06-01"})
    request = Request(settings["endpoint"], data=json.dumps(payload).encode(), headers=headers)
    started = time.monotonic()
    try:
        with open_provider(request, timeout=240) as connection:
            body = connection.read()
        (target / "response.raw").write_bytes(body)
        if fatal_provider_error(body):
            raise FatalInferenceError("provider reported an authentication, quota, or model configuration error")
        try:
            response = parse_response(body)
        except (ValueError, TypeError) as error:
            raise InvalidOutputError("provider returned an unusable response envelope") from error
        atomic_json(target / "response.json", response)
        if response.get("model") not in allowed_reported_models:
            raise FatalInferenceError(f"response model differs from requested model: {response.get('model')}")
        if response.get("choices") and response["choices"][0].get("finish_reason") != "stop":
            raise InvalidOutputError(f"unfinished classification: {response['choices'][0].get('finish_reason')}")
        try:
            prediction, output_format = parse_prediction_text(prediction_text(response))
            prediction = validate_prediction(prediction)
        except (ValueError, KeyError, TypeError) as error:
            raise InvalidOutputError(f"invalid classification output: {type(error).__name__}") from error
        atomic_json(target / "receipt.json", dict(clip_id=row["id"], completed_at=now(), model=response.get("model"),
            response_id=response.get("id"), usage=normalize_usage(response.get("usage", {})), output_format=output_format,
            elapsed_seconds=round(time.monotonic() - started, 3)))
        atomic_json(target / "prediction.json", prediction)
        return prediction
    except Exception as error:
        failure = dict(error_type=type(error).__name__, message=str(error).replace(settings["api_key"], "[redacted]"),
                       failed_at=now(), elapsed_seconds=round(time.monotonic() - started, 3),
                       failure_kind="invalid_output" if isinstance(error, InvalidOutputError) else "request_error")
        if isinstance(error, (TimeoutError, ConnectionError, URLError)):
            failure["failure_kind"] = "transient_request"
        if isinstance(error, FatalInferenceError) or isinstance(error, ssl.SSLCertVerificationError):
            failure["failure_kind"] = "fatal"
        if isinstance(error, URLError) and isinstance(error.reason, ssl.SSLCertVerificationError):
            failure["failure_kind"] = "fatal"
        if isinstance(error, HTTPError):
            try:
                body = error.read().decode(errors="replace").replace(settings["api_key"], "[redacted]")
            except Exception as body_error:
                body = ""
                failure["error_body_read_error"] = type(body_error).__name__
            (target / "error.raw").write_text(body)
            failure.update(http_status=error.code, body=body[:30000], raw_error_sha256=sha256(target / "error.raw"))
            failure["failure_kind"] = ("fatal" if error.code in {401, 402, 403, 404} or fatal_provider_error(body)
                                       else "transient_request" if error.code in {408, 409, 425, 429} or error.code >= 500
                                       else "clip_error")
            try:
                failure["retry_after_seconds"] = min(300, max(0, float((error.headers or {}).get("Retry-After", 0))))
            except (TypeError, ValueError):
                pass
        atomic_json(target / "error.json", failure)
        error_class = FatalInferenceError if failure["failure_kind"] == "fatal" else InvalidOutputError if isinstance(error, InvalidOutputError) else ValueError
        raise error_class(f"inference failed on {row['id']}: {failure['error_type']}") from error


def archive_attempt(directory, sid):
    """Atomically preserve the whole prior attempt before creating another one."""
    with ATTEMPT_LOCK:
        return _archive_attempt(directory, sid)


def _archive_attempt(directory, sid):
    directory = Path(directory)
    source = directory / "clips" / sid
    if attempt_state(source) == "complete":
        raise FatalInferenceError("a completed prediction cannot be retried")
    history = directory / "attempts" / sid
    history.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split("-")[1]) for p in history.glob("attempt-*") if p.is_dir()]
    destination = history / f"attempt-{max(numbers, default=0) + 1:04d}"
    hashes = {p.name: sha256(p) for p in source.iterdir() if p.is_file()}
    os.rename(source, destination)
    atomic_json(destination / "archive.json", dict(archived_at=now(), files_sha256=hashes,
        reason="User-authorized retry; original request and response retained without edits."))
    return destination


def recover_saved_prediction(target, allowed_reported_models):
    raw = Path(target) / "response.raw"
    if not raw.exists():
        return None
    try:
        response = parse_response(raw.read_bytes())
        if response.get("model") not in allowed_reported_models:
            raise FatalInferenceError("saved response reports an unauthorized model")
        if response.get("choices") and response["choices"][0].get("finish_reason") != "stop":
            return None
        prediction, output_format = parse_prediction_text(prediction_text(response))
        prediction = validate_prediction(prediction)
    except FatalInferenceError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError):
        return None
    target = Path(target)
    failure = read_json(target / "error.json") if (target / "error.json").exists() else {}
    atomic_json(target / "recovery.json", dict(recovered_at=now(), method="Validate original completed saved response offline",
        response_sha256=sha256(raw), resubmitted=False, parser_sha256=sha256(Path(__file__))))
    receipt = read_json(target / "receipt.json") if (target / "receipt.json").exists() else None
    if receipt and (receipt.get("model") != response["model"] or receipt.get("response_id") != response.get("id")):
        raise FatalInferenceError("saved receipt and response identities differ")
    receipt = receipt or dict(clip_id=target.name, completed_at=now(), model=response["model"],
        response_id=response.get("id"), usage=normalize_usage(response.get("usage", {})),
        elapsed_seconds=failure.get("elapsed_seconds", 0))
    atomic_json(target / "receipt.json", dict(receipt, output_format=output_format, offline_recovered=True, recovered_at=now()))
    atomic_json(target / "prediction.json", prediction)
    return prediction


def predict_with_retries(root, directory, row, records, frames, prompt, settings, model,
                         allowed_reported_models, max_attempts=4, retry_delay=15, stop_event=None):
    target = Path(directory) / "clips" / row["id"]
    if attempt_state(target) == "complete":
        return read_json(target / "prediction.json")
    for attempt in range(max_attempts):
        if stop_event and stop_event.is_set():
            raise FatalInferenceError("batch stopped after a fatal provider or input error")
        if attempt_state(target) == "unresolved":
            error = read_json(target / "error.json") if (target / "error.json").exists() else {}
            if error.get("failure_kind") == "fatal" or error.get("http_status") in {401, 402, 403, 404}:
                if stop_event:
                    stop_event.set()
                raise FatalInferenceError(f"saved provider or identity error on {row['id']}")
            recovered = recover_saved_prediction(target, allowed_reported_models)
            if recovered is not None:
                return recovered
            archive_attempt(directory, row["id"])
        try:
            return predict_one(root, directory, row, records, frames, prompt, settings, model, allowed_reported_models)
        except FatalInferenceError:
            if stop_event:
                stop_event.set()
            raise
        except Exception as error:
            if not (target / "error.json").exists():
                if stop_event:
                    stop_event.set()
                raise FatalInferenceError(f"input or local preparation failed on {row['id']}") from error
            failure = read_json(target / "error.json")
            if failure.get("failure_kind") == "fatal":
                if stop_event:
                    stop_event.set()
                raise FatalInferenceError(f"provider or identity error on {row['id']}") from error
            if attempt + 1 == max_attempts or failure.get("failure_kind") == "clip_error":
                raise
            delay = max(min(300, retry_delay * 2 ** attempt), failure.get("retry_after_seconds", 0))
            atomic_json(target / "retry.json", dict(scheduled_at=now(), delay_seconds=delay,
                next_attempt_in_execution=attempt + 2, max_attempts=max_attempts))
            print(f"retry {row['id']} after {delay}s; attempt={attempt + 2}/{max_attempts}", flush=True)
            if stop_event:
                if stop_event.wait(delay):
                    raise FatalInferenceError("batch stopped during retry backoff")
            else:
                time.sleep(delay)


def collect(directory, records):
    with ATTEMPT_LOCK:
        return _collect(directory, records)


def _attempt_receipt(folder):
    if (folder / "receipt.json").exists():
        receipt = read_json(folder / "receipt.json")
        return dict(receipt, usage=normalize_usage(receipt.get("usage")))
    if (folder / "response.json").exists():
        response = read_json(folder / "response.json")
        error = read_json(folder / "error.json") if (folder / "error.json").exists() else {}
        return dict(model=response.get("model"), response_id=response.get("id"),
                    usage=normalize_usage(response.get("usage", {})), elapsed_seconds=error.get("elapsed_seconds", 0))
    return None


def _collect(directory, records):
    predictions, unresolved, receipts = {}, [], []
    for row in records:
        if row["split"] == "context":
            continue
        folder = Path(directory) / "clips" / row["id"]
        state = attempt_state(folder)
        if state == "complete":
            predictions[row["id"]] = read_json(folder / "prediction.json")
        elif state == "unresolved":
            unresolved.append(row["id"])
        receipt = _attempt_receipt(folder)
        if receipt:
            receipts.append(receipt)
    scoring_ids = {r["id"] for r in records if r["split"] != "context"}
    for folder in (Path(directory) / "attempts").glob("*/attempt-*"):
        if folder.parent.name in scoring_ids:
            receipt = _attempt_receipt(folder)
            if receipt:
                receipts.append(receipt)
    return predictions, unresolved, receipts


def publish_status(directory, records, status, message=None):
    predictions, unresolved, receipts = collect(directory, records)
    scopes = {"all": [r for r in records if r["split"] != "context"]}
    scopes.update({s: [r for r in records if r["split"] == s] for s in ["development", "test"]})
    selection = read_json(Path(directory) / "run.json")["identity"].get("selection")
    if selection is not None:
        scopes["pilot"] = [r for r in records if r["id"] in selection]
    result = dict(status=status, updated_at=now(), message=message, metrics={k: score(v, predictions) for k, v in scopes.items()},
        completed=len(predictions), unresolved=unresolved, target_total=len(scopes["all"]),
        uncertain=sum(p["uncertain"] for p in predictions.values()), mixed_view=sum(p["mixed_view"] for p in predictions.values()),
        usage={key: sum(r.get("usage", {}).get(key, 0) or 0 for r in receipts)
               for key in ["input_tokens", "output_tokens", "total_tokens"]},
        elapsed_request_seconds=sum(r.get("elapsed_seconds", 0) for r in receipts))
    result["reported_models"] = sorted({r["model"] for r in receipts if r.get("model")})
    result["failed"] = [sid for sid in unresolved if (Path(directory) / "clips" / sid / "error.json").exists()]
    result["in_flight"] = [sid for sid in unresolved if sid not in result["failed"]]
    result["pending"] = result["target_total"] - result["completed"] - len(unresolved)
    historical = list((Path(directory) / "attempts").glob("*/attempt-*/request.json"))
    result["request_attempts"] = len(historical) + sum((Path(directory) / "clips" / r["id"] / "request.json").exists()
                                                       for r in scopes["all"])
    result["retried_clips"] = len({p.parent.parent.name for p in historical})
    atomic_json(Path(directory) / "status.json", result)
    atomic_json(Path(directory) / "predictions.json", predictions)
    return result


def run(root, env_path, run_id="gpt-6.1-sol-5f-v1", model="gpt-6.1-sol", workers=4, limit=None,
        pilot_per_class=None, allowed_reported_models=None, continue_on_invalid_output=False,
        retry_failures=False, max_attempts=4, retry_delay=15):
    root = Path(root).resolve()
    if not 1 <= workers <= 12 or (limit is not None and limit < 1):
        raise ValueError("workers must be 1..12 and limit positive")
    if type(max_attempts) is not int or not 1 <= max_attempts <= 10 or not 0 <= retry_delay <= 300:
        raise ValueError("max attempts must be 1..10 and retry delay 0..300 seconds")
    settings = load_settings(env_path, model)
    if model.startswith(("deepseek", "gemini")):
        settings["endpoint"] = settings["endpoint"].removesuffix("/responses") + "/chat/completions"
    elif model == "claude-sonnet-5-5":
        settings["endpoint"] = settings["endpoint"].removesuffix("/responses") + "/messages"
    frames = load_inputs(root)
    records = read_json(root / "dataset/manifest.json")
    selection = pilot_ids(records, pilot_per_class) if pilot_per_class else None
    with claim_run(root, run_id):
        directory, config = prepare_run(root, run_id, model, settings["endpoint"], frames, selection, allowed_reported_models)
        completed, unresolved, _ = collect(directory, records)
        blocked = [] if retry_failures else [sid for sid in unresolved if not continue_on_invalid_output
                   or not (directory / "clips" / sid / "error.json").exists()
                   or read_json(directory / "clips" / sid / "error.json").get("failure_kind") != "invalid_output"]
        if blocked:
            publish_status(directory, records, "attention", "Unresolved request; explicit inspection required before retry.")
            raise ValueError("unresolved requests exist; refusing automatic retry")
        targets = [r for r in records if r["split"] != "context" and r["id"] not in completed
                   and (retry_failures or r["id"] not in unresolved)
                   and (selection is None or r["id"] in selection)]
        if limit is not None:
            targets = targets[:limit]
        execution = dict(started_at=now(), pending_at_start=len(targets), limit=limit, workers=workers,
                         continue_on_invalid_output=continue_on_invalid_output, skipped_invalid_output=unresolved,
                         retry_failures=retry_failures, max_attempts=max_attempts, retry_delay_seconds=retry_delay,
                         runner_sha256=sha256(Path(__file__)))
        atomic_json(directory / "execution.json", execution)
        atomic_json(directory / "executions" / f"{time.time_ns()}-{os.getpid()}.json", execution)
        prompt = (directory / "prompt.txt").read_text()
        publish_status(directory, records, "running")
        failures, fatal_failures = [], []
        stop_event = threading.Event()
        iterator = iter(targets)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            active = {}
            def submit():
                row = next(iterator, None)
                if row is not None:
                    predictor = predict_with_retries if retry_failures else predict_one
                    options = dict(max_attempts=max_attempts, retry_delay=retry_delay, stop_event=stop_event) if retry_failures else {}
                    future = executor.submit(predictor, root, directory, row, records, frames, prompt, settings, model,
                                             config["identity"]["allowed_reported_models"], **options)
                    active[future] = row["id"]
            for _ in range(workers):
                submit()
            while active:
                ready, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    sid = active.pop(future)
                    try:
                        future.result()
                    except Exception as error:
                        failures.append(f"{sid}: {error}")
                        if isinstance(error, FatalInferenceError) or not (retry_failures or continue_on_invalid_output and isinstance(error, InvalidOutputError)):
                            fatal_failures.append(failures[-1])
                            stop_event.set()
                    print(f"finished {sid}; failures={len(failures)}", flush=True)
                publish_status(directory, records, "stopping" if fatal_failures else "running", failures[0] if failures else None)
                if not fatal_failures:
                    for _ in ready:
                        submit()
        unresolved = collect(directory, records)[1]
        message = (failures[0] if failures else "Saved invalid outputs: " + ", ".join(unresolved)) if unresolved or failures else None
        status = publish_status(directory, records, "attention" if failures or unresolved else "partial", message)
        if status["completed"] == status["target_total"] and not status["unresolved"]:
            status = publish_status(directory, records, "complete")
        elif selection is not None and all(sid in collect(directory, records)[0] for sid in selection) and not failures:
            status = publish_status(directory, records, "pilot_complete")
        if fatal_failures:
            raise ValueError(fatal_failures[0])
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--env", type=Path, required=True)
    parser.add_argument("--run-id", default="gpt-6.1-sol-5f-v1")
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pilot-per-class", type=int)
    parser.add_argument("--allow-reported-model", action="append")
    parser.add_argument("--continue-on-invalid-output", action="store_true",
                        help="Save isolated invalid answers and continue other clips; never retry saved requests.")
    parser.add_argument("--retry-failures", action="store_true",
                        help="Authorize retrying saved failed/interrupted requests and keep other clips running.")
    parser.add_argument("--max-attempts", type=int, default=4, help="Maximum new calls per clip in this execution.")
    parser.add_argument("--retry-delay", type=float, default=15, help="Initial exponential retry delay, in seconds.")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.env, args.run_id, args.model, args.workers, args.limit,
                         args.pilot_per_class, args.allow_reported_model, args.continue_on_invalid_output,
                         args.retry_failures, args.max_attempts, args.retry_delay), ensure_ascii=False))


if __name__ == "__main__":
    main()
