# Chapter 1 Exercises
- [こちら](https://github.com/piesauce/llm-playbooks/tree/main/exercises/chapter_1/chat_with_your_pdf)を動くようにした

```sh
$ uv python pin 3.12
$ uv run python -m venv .venv
$ source .venv/bin/activate
$ uv pip sync requirements.txt
$ uv run app_gradio.py

$ mise run app_gradio
