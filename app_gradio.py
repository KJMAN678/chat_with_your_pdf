import gradio as gr
import os
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI


def process_pdf(file_path):
    try:
        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        except:
            loader = UnstructuredPDFLoader(file_path, strategy="ocr_only")
            documents = loader.load()

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        return Chroma.from_documents(documents, embeddings)
    except Exception as e:
        raise gr.Error(f"Error processing PDF: {str(e)}")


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

        memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True
        )
        return ConversationalRetrievalChain.from_llm(
            ChatOpenAI(temperature=0.1),
            vector_store.as_retriever(search_kwargs={"k": 3}),
            memory=memory,
        )
    except Exception as e:
        raise gr.Error(f"Error initializing chat: {str(e)}")


def upload_file(file, chat_history):
    if not file.name.endswith(".pdf"):
        raise gr.Error("Only PDF files are supported")

    vector_store = process_pdf(file.name)
    conversation_chain = setup_conversation_chain(vector_store)
    return conversation_chain, [
        ("System", "PDF processed successfully! Ask me anything about the document.")
    ]


def respond(query, chat_history, conversation_chain):
    if not conversation_chain:
        raise gr.Error("Please upload a PDF first")

    try:
        result = conversation_chain({"question": query})
        chat_history.append((query, result["answer"]))
        return "", chat_history
    except Exception as e:
        raise gr.Error(f"Error processing query: {str(e)}")


with gr.Blocks(title="PDF Chatbot", theme=gr.themes.Soft()) as app:
    gr.Markdown("# 📄 DocuBuddy - Ask Me Questions About Your Document")

    conversation_chain = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            upload_btn = gr.UploadButton(
                "📁 Upload PDF", file_types=[".pdf"], file_count="single"
            )

    chatbot = gr.Chatbot(label="Conversation", height=500)
    query = gr.Textbox(label="Your Question", placeholder="Type your question here...")
    clear_btn = gr.ClearButton([query, chatbot])

    upload_btn.upload(upload_file, [upload_btn, chatbot], [conversation_chain, chatbot])
    query.submit(respond, [query, chatbot, conversation_chain], [query, chatbot])

if __name__ == "__main__":
    app.launch(share=True)
