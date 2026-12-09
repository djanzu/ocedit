# ocedit

DGX Spark などで動かしている LLM ランナー（Ollama / llama.cpp / vLLM など）のモデルを、手元の opencode の設定ファイル（`opencode.json`）に登録するツールです。

ホスト名を渡すと、ランナーの種類とモデル一覧を自動で調べて `opencode.json` に追記します。新しいランナーやモデルを立ち上げるたびに JSON を手で書く必要がなくなります。

## 必要なもの

- Python 3.9 以上
- 追加のパッケージは不要です（標準ライブラリのみ）

## クイックスタート

```bash
# DGX Spark を調べて、見つかったモデルを選んで追加する
python3 ocedit.py add spark.local
```

実行すると、見つかったモデルが番号付きで表示されます。

```
Ollama @ http://spark.local:11434
  *[1] qwen3:32b  ctx=32768
   [2] nomic-embed-text:latest
追加するモデル番号（例: 1,3 / a=全部 / Enter=* 印 / n=スキップ）:
```

| 入力 | 動作 |
| --- | --- |
| `Enter` | `*` 印のモデル（埋め込みモデル以外）を追加 |
| `1,3` | 指定した番号のモデルを追加 |
| `a` | すべて追加 |
| `n` | このランナーはスキップ |

書き込む前に変更内容の差分を表示します。追加したモデルは、opencode で `spark-ollama/qwen3:32b` のような名前で選べます。

毎回ホスト名を打つのが面倒なら、環境変数に入れておくと `add` だけで済みます。

```bash
export OCEDIT_HOST=spark.local
python3 ocedit.py add -y
```

## コマンド

### add：ランナーを調べてモデルを追加する

```bash
python3 ocedit.py add [HOST] [オプション]
```

`HOST` の書き方によって、調べる範囲が変わります。

| 書き方 | 調べる範囲 |
| --- | --- |
| `spark.local` | 下記の「調べるポート」すべて |
| `spark.local:8001` | そのポートだけ |
| `http://spark.local:8001/v1` | その URL だけ（末尾の `/v1` はあってもなくてもよい） |

主なオプション:

| オプション | 説明 |
| --- | --- |
| `-y`, `--yes` | 確認せずに、埋め込みモデル以外をすべて追加する |
| `--prune` | ランナーから消えたモデルを設定からも削除する |
| `--overwrite` | 登録済みのモデルの設定も上書きする |
| `-p PORT`, `--port PORT` | 調べるポートを追加する（複数回指定できる） |
| `--prefix NAME` | provider ID の接頭辞（既定: `spark`） |
| `--label NAME` | opencode に表示される provider 名（既定: `DGX Spark`） |
| `--api-key KEY` | API キー（`{env:環境変数名}` 形式も可、既定: `OCEDIT_API_KEY`） |
| `--api-key-env VAR` | API キーの環境変数名（`opencode.json` には `{env:VAR}` として保存） |
| `--context N` | コンテキスト長を手動で指定する |
| `--output N` | 最大出力トークン数を手動で指定する |
| `--timeout SEC` | 1 回の問い合わせのタイムアウト秒数（既定: 2） |
| `-n`, `--dry-run` | 差分を表示するだけで、書き込まない |
| `-c PATH`, `--config PATH` | 書き込む設定ファイルを指定する |

### list：登録済みの provider とモデルを表示する

```bash
python3 ocedit.py list
```

### remove：provider やモデルを削除する

```bash
python3 ocedit.py remove spark-vllm              # provider ごと削除
python3 ocedit.py remove spark-ollama qwen3:32b  # モデルを 1 つだけ削除
```

## よくある使い方

**vLLM や llama.cpp でモデルを入れ替えたとき**

vLLM と llama.cpp は、1 つのサーバーで 1 つのモデルを動かす使い方が多いです。入れ替えたら `--prune` を付けて実行すると、古いモデルが消えて新しいモデルだけが残ります。

```bash
python3 ocedit.py add spark.local:8000 -y --prune
```

**同じランナーを複数のポートで動かしているとき**

たとえば vLLM を 8000 と 8001 で動かしている場合は、`-p` でポートを足します。2 つ目は `spark-vllm-8001` という ID で登録されます。

```bash
python3 ocedit.py add spark.local -p 8001
```

**LiteLLM など認証キーが必要なサービスを使うとき**

API キーを `opencode.json` に直接書きたくない場合は、`--api-key-env`（または `--api-key '{env:変数名}'`）を使うと `{env:変数名}` の参照形式で保存できます。

```bash
export LITELLM_API_KEY=sk-...
python3 ocedit.py add http://spark.local:4000 --api-key-env LITELLM_API_KEY --prefix litellm --label LiteLLM
```

認証が必要なエンドポイントに対してキーを指定せずに実行した場合は、対話モードでは入力プロンプトが表示され、`-y` や非対話環境では認証エラーとして通知されます。また、`opencode.json` に既に `apiKey` が設定されているプロバイダは再指定なしで更新できます。

**プロジェクト単位の設定に書きたいとき**

```bash
python3 ocedit.py add spark.local -c ./opencode.json
```

## 仕組み

### 調べるポート

| ポート | ランナー |
| --- | --- |
| 11434 | Ollama |
| 8000 | vLLM |
| 8080 | llama.cpp（llama-server） |
| 30000 | SGLang |
| 1234 | LM Studio |
| 4000 | LiteLLM |

各ポートの `/v1/models` に問い合わせ、返事があったものを登録対象にします。OpenAI 互換の `/v1/models` を持っていれば、上の表にないランナーでも登録できます。

### ランナーの判別

1. `/v1/models` の `owned_by` が `vllm`、`llamacpp`、`sglang` なら、それぞれのランナーと判断します。
2. `/api/version` が応答すれば Ollama と判断します。
3. `/model/info`（または `/v1/model/info`）が応答すれば LiteLLM と判断します。
4. どれでもなければ、ポート番号から推測します。

### コンテキスト長

opencode は `limit.context` を見て、会話が長くなったときに要約（compaction）するかどうかを決めます。そのため、取得できた場合は自動で設定します。

| ランナー | 取得元 |
| --- | --- |
| vLLM | `/v1/models` の `max_model_len` |
| llama.cpp | `/props` の `n_ctx`（取れなければ学習時のコンテキスト長） |
| Ollama | Modelfile の `num_ctx`（なければモデル本来のコンテキスト長） |
| LiteLLM | `/model/info` の `max_input_tokens`（最大出力も `max_output_tokens` から取得） |

最大出力（`limit.output`）は `min(16384, コンテキスト長 / 4)` にします。vLLM は「入力トークン数＋最大出力」がコンテキスト長を超えるとエラーを返すため、出力側を控えめにしています。

### 書き込まれる内容

次のような provider が追加されます。

```json
{
  "provider": {
    "spark-vllm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "DGX Spark (vLLM)",
      "options": {
        "baseURL": "http://spark.local:8000/v1"
      },
      "models": {
        "openai/gpt-oss-120b": {
          "name": "openai/gpt-oss-120b",
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

- 既に同じ `baseURL` の provider があれば、その provider にモデルを足します。
- 登録済みのモデルは上書きしません。手で調整した設定はそのまま残ります（上書きしたいときは `--overwrite`）。
- 書き込む前に、元のファイルを `opencode.json.bak` として保存します。

### 設定ファイルの場所

`-c` を指定しなければ、次の順に探します。

1. 環境変数 `OPENCODE_CONFIG` のパス
2. `~/.config/opencode/opencode.json`
3. `~/.config/opencode/opencode.jsonc`

どれもなければ `~/.config/opencode/opencode.json` を新しく作ります。

## 注意点

- **コメントは消えます。** `opencode.json` にコメント（`//` や `/* */`）があると、書き込み時に消えます。その場合は警告を表示し、元のファイルは `.bak` に残ります。
- **Ollama のコンテキスト長は実際と異なる場合があります。** Modelfile で `num_ctx` を指定していないと、モデル本来の長さを登録します。Ollama が実際に使う長さはもっと短いことがあるので、必要に応じて `--context` で指定してください。
- **埋め込みモデルの判定は名前だけで行います。** 名前に `embed` を含むモデルを初期選択から外しているだけです。
