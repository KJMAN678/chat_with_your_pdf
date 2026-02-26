# Chapter 1 Exercises

## Chat with your PDF: DocuBuddy 
- Jupyter Notebook Code
- Streamlit deployment: https://docubuddy.streamlit.app/
- Gradio deployment: [at2507/DocuBuddy](https://huggingface.co/spaces/at2507/DocuBuddy)

```sh
$ uv python pin 3.12
$ uv run python -m venv .venv
$ source .venv/bin/activate
$ uv pip sync requirements.txt
$ uv run app_gradio.py

$ mise run app_gradio
