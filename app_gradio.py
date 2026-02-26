import logging
import os

import gradio as gr
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def process_pdf(file_path):
    try:
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        except Exception:
            loader = UnstructuredPDFLoader(file_path, strategy="ocr_only")
            documents = loader.load()

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vs = Chroma.from_documents(documents, embeddings)

        # ── A) PDFロード直後 ──
        total_chars = sum(len(d.page_content) for d in documents)
        logger.info(
            "[A] PDF loaded: pages=%d, total_chars=%d", len(documents), total_chars
        )
        if documents:
            logger.info("[A] First 200 chars: %s", documents[0].page_content[:200])

        # ── B) チャンク後 ──
        stored = vs._collection.count()
        lengths = [len(d.page_content) for d in documents]
        empty_count = sum(1 for length in lengths if length == 0)
        avg_len = sum(lengths) / len(lengths) if lengths else 0
        logger.info(
            "[B] Chunks stored=%d, avg_len=%.0f, empty=%d", stored, avg_len, empty_count
        )

        return vs
    except Exception as e:
        raise gr.Error(f"Error processing PDF: {str(e)}") from e


def setup_conversation_chain(vector_store):
    try:
        # mise から注入された env を読む
        api_key = os.getenv("OPEN_AI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise gr.Error(
                "OPEN_AI_API_KEY (or OPENAI_API_KEY) is not set in environment."
            )
        if not api_key.startswith("sk-"):
            raise gr.Error("Invalid API key format in environment variable.")

        # LangChain/OpenAI 実装が参照する名前に寄せる（互換性のため OPENAI_API_KEY にも入れる）
        os.environ["OPENAI_API_KEY"] = api_key

        return ConversationalRetrievalChain.from_llm(
            ChatOpenAI(temperature=0.1),
            vector_store.as_retriever(search_kwargs={"k": 3}),
        )
    except Exception as e:
        raise gr.Error(f"Error initializing chat: {str(e)}") from e


def upload_file(file, chat_history):
    if not file.name.endswith(".pdf"):
        raise gr.Error("Only PDF files are supported")

    vector_store = process_pdf(file.name)
    conversation_chain = setup_conversation_chain(vector_store)
    msgs = [
        {
            "role": "assistant",
            "content": "PDF processed successfully! Ask me anything about the document.",
        }
    ]
    return conversation_chain, msgs, msgs


def normalize_history(chat_history):
    if not chat_history:
        return []

    # すでに messages 形式
    if isinstance(chat_history[0], dict):
        return chat_history

    # 旧 tuple 形式: [(user, bot), ...]
    msgs = []
    for item in chat_history:
        if isinstance(item, tuple) and len(item) == 2:
            u, a = item
            if u is not None:
                msgs.append({"role": "user", "content": str(u)})
            if a is not None:
                msgs.append({"role": "assistant", "content": str(a)})
        else:
            # 想定外が混じっても落とさない
            msgs.append({"role": "assistant", "content": str(item)})
    return msgs


def respond(query, chat_history, conversation_chain):
    if not conversation_chain:
        raise gr.Error("Please upload a PDF first")

    try:
        # chat_history を LangChain の HumanMessage/AIMessage に変換
        from langchain_core.messages import AIMessage, HumanMessage

        lc_history = []
        for msg in normalize_history(chat_history):
            if msg["role"] == "user":
                lc_history.append(HumanMessage(content=msg["content"]))
            else:
                lc_history.append(AIMessage(content=msg["content"]))

        result = conversation_chain.invoke(
            {"question": query, "chat_history": lc_history}
        )
        answer = result["answer"]

        # ── C) 質問ごとの retriever ヒット ──
        retriever = conversation_chain.retriever
        docs = retriever.invoke(query)
        logger.info("[C] Query: %s", query[:80])
        logger.info("[C] Retrieved docs=%d", len(docs))
        for i, d in enumerate(docs):
            logger.info(
                "[C]  doc[%d] len=%d preview=%.120s",
                i,
                len(d.page_content),
                d.page_content[:120],
            )

        chat_history = normalize_history(chat_history)
        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": answer})

        return "", chat_history
    except Exception as e:
        raise gr.Error(f"Error processing query: {str(e)}") from e


with gr.Blocks(title="PDF Chatbot", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 📄 DocuBuddy - Ask Me Questions About Your Document")

    conversation_chain = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            upload_btn = gr.UploadButton(
                "📁 Upload PDF", file_types=[".pdf"], file_count="single"
            )

    chatbot = gr.Chatbot(label="Conversation", height=500)
    chat_state = gr.State([])  # messages形式の履歴
    query = gr.Textbox(label="Your Question", placeholder="Type your question here...")
    clear_btn = gr.ClearButton([query, chatbot])

    upload_btn.upload(
        upload_file, [upload_btn, chatbot], [conversation_chain, chatbot, chat_state]
    )
    query.submit(
        respond,
        inputs=[query, chat_state, conversation_chain],
        outputs=[query, chat_state],
    ).then(
        lambda h: h,
        inputs=chat_state,
        outputs=chatbot,
    )

if __name__ == "__main__":
    app.launch(share=True)
