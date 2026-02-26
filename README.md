# Chapter 1 Exercises
- [こちら](https://github.com/piesauce/llm-playbooks/tree/main/exercises/chapter_1/chat_with_your_pdf)を動くようにした

```sh
# 仮想環境作成
$ uv python pin 3.12
$ uv run python -m venv .venv
$ source .venv/bin/activate

# 環境変数ファイルを作成してコピー
$ mise run make_env
- .env ファイルの OPEN_AI_API_KEY="sk-hogehoge" を更新

# ライブラリのインストール + 実行
$ mise run app_gradio

http://127.0.0.1:7860

$ mise run lint
$ mise run fix
```
