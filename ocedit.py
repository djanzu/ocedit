#!/usr/bin/env python3
"""DGX Spark などで動かしている LLM ランナーのモデルを opencode.json に登録するツール.

ollama / llama.cpp (llama-server) / vLLM / SGLang / LM Studio / LiteLLM など、
OpenAI 互換の /v1/models を持つランナーを自動検出して provider を追加・更新する。
標準ライブラリのみで動作する。

使い方:
    ocedit.py add spark.local                  # 既知ポートを走査して検出したモデルを追加
    ocedit.py add spark.local -p 8001          # 既知ポート + 8001 を走査
    ocedit.py add http://spark.local:8001      # 指定 URL だけを見る
    ocedit.py add http://spark.local:4000 --api-key-env LITELLM_API_KEY
    ocedit.py add spark.local -y --prune       # 全モデルを確認なしで追加し、消えたモデルを削除
    ocedit.py list                             # 登録済み provider / model の一覧
    ocedit.py remove spark-vllm                # provider ごと削除
    ocedit.py remove spark-ollama qwen3:32b    # モデル単位で削除

HOST を省略すると環境変数 OCEDIT_HOST、API キーを省略すると OCEDIT_API_KEY を使う。
"""

from __future__ import annotations

import argparse
import difflib
import getpass
import json
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

KNOWN_PORTS = {
    11434: "ollama",
    8000: "vllm",
    8080: "llamacpp",
    30000: "sglang",
    1234: "lmstudio",
    4000: "litellm",
}

RUNNER_LABELS = {
    "ollama": "Ollama",
    "vllm": "vLLM",
    "llamacpp": "llama.cpp",
    "sglang": "SGLang",
    "lmstudio": "LM Studio",
    "litellm": "LiteLLM",
    "openai": "OpenAI互換",
    "tensorfold": "tensorfold",
}

SCHEMA_URL = "https://opencode.ai/config.json"


# ---------------------------------------------------------------- HTTP / 認証

def parse_env_ref(api_key: str) -> str | None:
    """'{env:VAR}' 形式なら環境変数名 VAR を返す."""
    if api_key.startswith("{env:") and api_key.endswith("}"):
        name = api_key[5:-1].strip()
        return name or None
    return None


def resolve_api_key(api_key: str | None) -> str | None:
    """'{env:VAR}' 形式を環境変数の値に展開する."""
    if not api_key:
        return None
    env_name = parse_env_ref(api_key)
    if env_name is not None:
        return os.environ.get(env_name) or None
    return api_key


def http_request_json(
    url: str,
    timeout: float,
    api_key: str | None = None,
    body: dict | None = None,
) -> tuple[dict | list | None, int | None]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "ocedit/1.0",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return json.loads(res.read().decode("utf-8")), res.status
    except urllib.error.HTTPError as e:
        return None, e.code
    except (urllib.error.URLError, OSError, ValueError):
        return None, None


def http_json(url: str, timeout: float, api_key: str | None = None, body: dict | None = None):
    data, _ = http_request_json(url, timeout, api_key, body)
    return data


# ---------------------------------------------------------------- 検出

def litellm_models_info(base: str, timeout: float, api_key: str | None) -> dict[str, dict] | None:
    """LiteLLM の /model/info を取得し、model_name ごとのメタデータを返す."""
    info, status = http_request_json(f"{base}/model/info", timeout, api_key)
    if status == 404:
        info, _ = http_request_json(f"{base}/v1/model/info", timeout, api_key)
    if not isinstance(info, dict) or not isinstance(info.get("data"), list):
        return None
    entries = info["data"]
    if not any(isinstance(e, dict) and ("model_info" in e or "litellm_params" in e) for e in entries):
        return None
    result: dict[str, dict] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("model_name")
        if not name:
            continue
        mi = entry.get("model_info") or {}
        if not isinstance(mi, dict):
            mi = {}
        ctx = mi.get("max_input_tokens") or mi.get("max_context_length")
        out = mi.get("max_output_tokens") or mi.get("max_tokens")
        mode = mi.get("mode")
        cur = result.setdefault(name, {"context": None, "output": None, "mode": None})
        if isinstance(ctx, int) and ctx > 0 and cur["context"] is None:
            cur["context"] = ctx
        if isinstance(out, int) and out > 0 and cur["output"] is None:
            cur["output"] = out
        if isinstance(mode, str) and cur["mode"] is None:
            cur["mode"] = mode
    return result


def detect_runner(
    base: str,
    port: int,
    models_json: dict,
    timeout: float,
    api_key: str | None,
) -> tuple[str, dict[str, dict] | None]:
    owners = {str(m.get("owned_by", "")).lower() for m in models_json.get("data", [])}
    if "vllm" in owners:
        return "vllm", None
    if "llamacpp" in owners:
        return "llamacpp", None
    if "sglang" in owners:
        return "sglang", None
    ver = http_json(f"{base}/api/version", timeout, api_key)
    if isinstance(ver, dict) and "version" in ver:
        return "ollama", None
    litellm_info = litellm_models_info(base, timeout, api_key)
    if litellm_info is not None:
        return "litellm", litellm_info
    return KNOWN_PORTS.get(port, "openai"), None


def ollama_context(base: str, model_id: str, timeout: float, api_key: str | None) -> int | None:
    info = http_json(f"{base}/api/show", timeout, api_key, body={"model": model_id})
    if not isinstance(info, dict):
        return None
    # Modelfile で num_ctx が指定されていればそれが実際のコンテキスト長
    for line in str(info.get("parameters", "")).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "num_ctx" and parts[1].isdigit():
            return int(parts[1])
    for key, value in (info.get("model_info") or {}).items():
        if key.endswith(".context_length") and isinstance(value, int):
            return value
    return None


def llamacpp_context(base: str, timeout: float, api_key: str | None) -> int | None:
    props = http_json(f"{base}/props", timeout, api_key)
    if isinstance(props, dict):
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        if isinstance(n_ctx, int) and n_ctx > 0:
            return n_ctx
    return None


def probe(base: str, port: int, timeout: float, api_key: str | None) -> dict | None:
    """base (例: http://spark:8000) を調べ、ランナー種別とモデル一覧を返す."""
    models_json, status = http_request_json(f"{base}/v1/models", timeout, api_key)
    if status in (401, 403):
        return {"base": base, "port": port, "auth_error": status}
    if not isinstance(models_json, dict) or not isinstance(models_json.get("data"), list):
        return None
    runner, litellm_info = detect_runner(base, port, models_json, timeout, api_key)

    shared_ctx = llamacpp_context(base, timeout, api_key) if runner == "llamacpp" else None
    models = []
    for m in models_json["data"]:
        model_id = m.get("id")
        if not model_id:
            continue
        ctx = None
        out = None
        is_embedding = "embed" in model_id.lower()
        if runner == "vllm":
            ctx = m.get("max_model_len")
        elif runner == "llamacpp":
            ctx = shared_ctx or (m.get("meta") or {}).get("n_ctx_train")
        elif runner == "ollama":
            ctx = ollama_context(base, model_id, timeout, api_key)
        elif runner == "litellm" and litellm_info:
            li = litellm_info.get(model_id) or {}
            ctx = li.get("context")
            out = li.get("output")
            if li.get("mode") == "embedding":
                is_embedding = True
        models.append({
            "id": model_id,
            "context": ctx if isinstance(ctx, int) else None,
            "output": out if isinstance(out, int) else None,
            "is_embedding": is_embedding,
        })
    return {"base": base, "port": port, "runner": runner, "models": models}


def targets_from(host_or_url: str, extra_ports: list[int]) -> list[tuple[str, int]]:
    if "://" in host_or_url:
        u = urlparse(host_or_url)
        port = u.port or (443 if u.scheme == "https" else 80)
        path = u.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        return [(f"{u.scheme}://{u.netloc}{path}", port)]
    if ":" in host_or_url and not host_or_url.startswith("["):
        host, port = host_or_url.rsplit(":", 1)
        return [(f"http://{host}:{port}", int(port))]
    ports = list(dict.fromkeys([*KNOWN_PORTS, *extra_ports]))
    return [(f"http://{host_or_url}:{p}", p) for p in ports]


# ---------------------------------------------------------------- 設定ファイル

def default_config_path() -> Path:
    if os.environ.get("OPENCODE_CONFIG"):
        return Path(os.environ["OPENCODE_CONFIG"]).expanduser()
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "opencode"
    for name in ("opencode.json", "opencode.jsonc"):
        if (base / name).exists():
            return base / name
    return base / "opencode.json"


def strip_jsonc(text: str) -> tuple[str, bool]:
    """// と /* */ コメント、末尾カンマを取り除く. (結果, コメントがあったか)"""
    out, i, n, had_comment = [], 0, len(text), False
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            had_comment = True
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            had_comment = True
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif c == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
            else:
                out.append(c)
                i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out), had_comment


def load_existing_api_keys(path: Path) -> dict[str, str]:
    """既存の opencode.json から baseURL -> apiKey の対応を読み込む（警告なし）."""
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        text, _ = strip_jsonc(raw)
        cfg = json.loads(text)
    except (OSError, ValueError):
        return {}
    keys: dict[str, str] = {}
    for p in (cfg.get("provider") or {}).values():
        if not isinstance(p, dict):
            continue
        opts = p.get("options") or {}
        if not isinstance(opts, dict):
            continue
        base_url = str(opts.get("baseURL", "")).rstrip("/")
        api_key = opts.get("apiKey")
        if base_url and isinstance(api_key, str) and api_key:
            keys[base_url] = api_key
    return keys


def load_config(path: Path) -> tuple[dict, str]:
    if not path.exists():
        return {"$schema": SCHEMA_URL}, ""
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {"$schema": SCHEMA_URL}, raw
    text, had_comment = strip_jsonc(raw)
    if had_comment:
        print(f"注意: {path} のコメントは書き込み時に失われます（.bak に元ファイルを残します）", file=sys.stderr)
    return json.loads(text), raw


def save_config(path: Path, config: dict, original: str, dry_run: bool) -> None:
    new = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    if new == original:
        print("変更はありません。")
        return
    diff = difflib.unified_diff(
        original.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=f"{path} (現在)", tofile=f"{path} (変更後)",
    )
    sys.stdout.writelines(diff)
    if dry_run:
        print("\n--dry-run のため書き込みません。")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".opencode-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(new)
    os.replace(tmp, path)
    print(f"\n{path} を更新しました。")


# ---------------------------------------------------------------- 編集

def provider_id_for(providers: dict, prefix: str, runner: str, port: int, base_url: str) -> str:
    for pid, p in providers.items():
        if (p.get("options") or {}).get("baseURL", "").rstrip("/") == base_url:
            return pid
    base_pid = f"{prefix}-{runner}"
    if base_pid not in providers:
        return base_pid
    port_pid = f"{base_pid}-{port}"
    if port_pid not in providers:
        return port_pid
    n = 2
    while f"{port_pid}-{n}" in providers:
        n += 1
    return f"{port_pid}-{n}"


def choose_models(found: dict, assume_yes: bool) -> list[dict]:
    models = found["models"]
    default = [m for m in models if not m.get("is_embedding")]
    if assume_yes or not sys.stdin.isatty():
        return default
    print(f"\n{RUNNER_LABELS[found['runner']]} @ {found['base']}")
    for i, m in enumerate(models, 1):
        ctx = f"  ctx={m['context']}" if m["context"] else ""
        mark = "*" if m in default else " "
        print(f"  {mark}[{i}] {m['id']}{ctx}")
    ans = input("追加するモデル番号（例: 1,3 / a=全部 / Enter=* 印 / n=スキップ）: ").strip().lower()
    if ans == "":
        return default
    if ans == "a":
        return models
    if ans == "n":
        return []
    picked = []
    for token in ans.replace(" ", "").split(","):
        if token.isdigit() and 1 <= int(token) <= len(models):
            picked.append(models[int(token) - 1])
    return picked


def model_entry(m: dict, args) -> dict:
    entry: dict = {"name": m["id"]}
    ctx = args.context or m["context"]
    if ctx:
        output = args.output or m.get("output") or min(16384, ctx // 4)
        entry["limit"] = {"context": ctx, "output": output}
    return entry


def resolve_stored_and_probe_key(raw_spec: str) -> tuple[str, str | None, str | None]:
    """(保存値, 接続用キー, 不足している環境変数名) を返す."""
    env_name = parse_env_ref(raw_spec)
    if env_name is not None:
        val = os.environ.get(env_name) or None
        return raw_spec, val, (None if val else env_name)
    return raw_spec, raw_spec, None


def cmd_add(args) -> int:
    host = args.host or os.environ.get("OCEDIT_HOST")
    if not host:
        print("HOST を指定するか、環境変数 OCEDIT_HOST を設定してください。", file=sys.stderr)
        return 2

    explicit_stored_key: str | None = None
    explicit_probe_key: str | None = None
    key_spec: str | None = None
    if args.api_key_env:
        key_spec = f"{{env:{args.api_key_env}}}"
    elif args.api_key:
        key_spec = args.api_key
    elif os.environ.get("OCEDIT_API_KEY"):
        key_spec = os.environ["OCEDIT_API_KEY"]

    if key_spec is not None:
        explicit_stored_key, explicit_probe_key, missing_env = resolve_stored_and_probe_key(key_spec)
        if missing_env:
            print(f"環境変数 {missing_env} が設定されていません。", file=sys.stderr)
            return 2

    path = Path(args.config).expanduser() if args.config else default_config_path()
    existing_keys = load_existing_api_keys(path)

    targets = targets_from(host, args.port)
    print(f"検出中: {', '.join(b for b, _ in targets)}")

    def probe_target(target: tuple[str, int]) -> dict | None:
        base, port = target
        key = explicit_probe_key or resolve_api_key(existing_keys.get(f"{base}/v1"))
        return probe(base, port, args.timeout, key)

    with ThreadPoolExecutor(max_workers=len(targets)) as ex:
        raw_results = [r for r in ex.map(probe_target, targets) if r]

    results = [r for r in raw_results if not r.get("auth_error")]
    auth_failed = [r for r in raw_results if r.get("auth_error")]
    prompted_keys: dict[str, str] = {}

    if auth_failed:
        if not args.yes and sys.stdin.isatty():
            for af in auth_failed:
                base, port, status = af["base"], af["port"], af["auth_error"]
                if explicit_probe_key:
                    print(f"\n指定された API キーで認証に失敗しました (HTTP {status}): {base}")
                else:
                    print(f"\n認証が必要です (HTTP {status}): {base}")
                try:
                    entered = getpass.getpass("API キーを入力（{env:環境変数名} も可 / Enter でスキップ）: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    entered = ""
                if not entered:
                    continue
                stored_val, probe_key, missing_env = resolve_stored_and_probe_key(entered)
                if missing_env:
                    print(f"環境変数 {missing_env} が設定されていません。", file=sys.stderr)
                    continue
                retry = probe(base, port, args.timeout, probe_key)
                if retry and not retry.get("auth_error"):
                    results.append(retry)
                    prompted_keys[base] = stored_val
                elif retry and retry.get("auth_error"):
                    print(f"認証に失敗しました (HTTP {retry['auth_error']}): {base}", file=sys.stderr)
                else:
                    print(f"接続できませんでした: {base}", file=sys.stderr)
        else:
            for af in auth_failed:
                print(
                    f"認証エラー (HTTP {af['auth_error']}): {af['base']} — "
                    f"--api-key / --api-key-env / OCEDIT_API_KEY を指定してください",
                    file=sys.stderr,
                )

    if not results:
        if not auth_failed:
            print("OpenAI 互換のエンドポイントが見つかりませんでした。", file=sys.stderr)
        elif not args.yes and sys.stdin.isatty():
            print("追加できるエンドポイントがありませんでした。", file=sys.stderr)
        return 1

    config, original = load_config(path)
    providers = config.setdefault("provider", {})

    for found in results:
        base_url = f"{found['base']}/v1"
        pid = provider_id_for(providers, args.prefix, found["runner"], found["port"], base_url)
        selected = choose_models(found, args.yes)
        if not selected and not args.prune:
            continue
        label = RUNNER_LABELS[found["runner"]]
        if pid != f"{args.prefix}-{found['runner']}":
            label = f"{label}:{found['port']}"
        provider = providers.setdefault(pid, {
            "npm": "@ai-sdk/openai-compatible",
            "name": f"{args.label} ({label})",
            "options": {"baseURL": base_url},
        })
        api_key_to_save = prompted_keys.get(found["base"]) or explicit_stored_key
        if api_key_to_save:
            provider.setdefault("options", {})["apiKey"] = api_key_to_save
        models = provider.setdefault("models", {})
        for m in selected:
            if m["id"] not in models or args.overwrite:
                models[m["id"]] = model_entry(m, args)
        if args.prune:
            served = {m["id"] for m in found["models"]}
            for mid in [k for k in models if k not in served]:
                del models[mid]
        print(f"  {pid}: {len(selected)} モデルを選択")

    save_config(path, config, original, args.dry_run)
    return 0


def cmd_list(args) -> int:
    path = Path(args.config).expanduser() if args.config else default_config_path()
    config, _ = load_config(path)
    print(path)
    for pid, p in (config.get("provider") or {}).items():
        print(f"  {pid}  {p.get('name', '')}  {(p.get('options') or {}).get('baseURL', '')}")
        for mid, m in (p.get("models") or {}).items():
            ctx = (m.get("limit") or {}).get("context")
            print(f"      {pid}/{mid}" + (f"  ctx={ctx}" if ctx else ""))
    return 0


def cmd_remove(args) -> int:
    path = Path(args.config).expanduser() if args.config else default_config_path()
    config, original = load_config(path)
    providers = config.get("provider") or {}
    if args.provider not in providers:
        print(f"provider '{args.provider}' はありません。", file=sys.stderr)
        return 1
    if args.model:
        models = providers[args.provider].get("models") or {}
        if args.model not in models:
            print(f"model '{args.model}' はありません。", file=sys.stderr)
            return 1
        del models[args.model]
    else:
        del providers[args.provider]
    save_config(path, config, original, args.dry_run)
    return 0


def main() -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", help="opencode.json のパス（既定: ~/.config/opencode/opencode.json）")
    common.add_argument("-n", "--dry-run", action="store_true", help="差分を表示するだけで書き込まない")

    ap = argparse.ArgumentParser(description="ローカル LLM ランナーのモデルを opencode.json に登録する")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", parents=[common], help="ランナーを検出してモデルを追加する")
    a.add_argument("host", nargs="?", help="ホスト名 / host:port / URL（既定: $OCEDIT_HOST）")
    a.add_argument("-p", "--port", type=int, action="append", default=[], help="追加で走査するポート（複数可）")
    a.add_argument("-y", "--yes", action="store_true", help="確認せず全モデル（embedding 以外）を追加")
    a.add_argument("--prune", action="store_true", help="ランナーから消えたモデルを設定から削除")
    a.add_argument("--overwrite", action="store_true", help="登録済みモデルの設定も上書きする")
    a.add_argument("--prefix", default="spark", help="provider ID の接頭辞（既定: spark）")
    a.add_argument("--label", default="DGX Spark", help="provider 表示名（既定: DGX Spark）")
    key_group = a.add_mutually_exclusive_group()
    key_group.add_argument("--api-key", help="API キー（{env:環境変数名} 形式も可、既定: $OCEDIT_API_KEY）")
    key_group.add_argument("--api-key-env", metavar="VAR", help="API キーの環境変数名（opencode.json には {env:VAR} として保存）")
    a.add_argument("--context", type=int, help="コンテキスト長を手動指定")
    a.add_argument("--output", type=int, help="最大出力トークン（既定: min(16384, context/4)）")
    a.add_argument("--timeout", type=float, default=2.0, help="HTTP タイムアウト秒（既定: 2）")
    a.set_defaults(func=cmd_add)

    ls = sub.add_parser("list", parents=[common], help="登録済みの provider / model を表示")
    ls.set_defaults(func=cmd_list)

    rm = sub.add_parser("remove", parents=[common], help="provider またはモデルを削除")
    rm.add_argument("provider")
    rm.add_argument("model", nargs="?")
    rm.set_defaults(func=cmd_remove)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
