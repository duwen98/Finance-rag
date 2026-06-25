"""Finance-RAG: 金融研报检索增强问答"""
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain


# ===== 加载文档 =====
def load_documents(file_path: str):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    print(f"加载了 {len(documents)} 个文档")
    return documents

# ===== 文本切割 =====
def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"切成了 {len(chunks)} 个文本块")
    return chunks

# ===== embedding+存向量数据库 =====
def create_vector_store(chunks):
    embeddings = ZhipuAIEmbeddings(
        model="embedding-3",
        api_key=os.environ.get("ZHIPU_API_KEY"),  # type: ignore
    )
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
    )
    print(f"向量数据库已创建，存储在 ./chroma_db")
    return vector_store

# ===== 组装检索+生成链 =====
def build_qa_chain(vector_store):
    llm = ChatOpenAI(
        model="glm-5.2",
        api_key=os.environ.get("ZHIPU_API_KEY"),  # type: ignore
        base_url="https://open.bigmodel.cn/api/paas/v4/",
        temperature=0.7,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是金融数据分析助手。基于以下参考内容回答问题，如果没有相关信息请明确说明。\n\n参考内容：\n{context}"),
        ("human", "{input}"),
    ])
    combine_chain = create_stuff_documents_chain(llm, prompt) # 内层链
    qa_chain = create_retrieval_chain( # 外层链
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        combine_docs_chain=combine_chain,
    )
    return qa_chain

# ===== 接收问题+调用链 =====
def ask_question(qa_chain, question):
    result = qa_chain.invoke({"input": question})
    return result

if __name__ == "__main__":
    file_path = "./apple_report.pdf"
    documents = load_documents(file_path)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    qa_chain = build_qa_chain(vector_store)
    question = "苹果公司2025年Q1的营收是多少？"
    print(f"问: {question}")
    answer = ask_question(qa_chain, question)
    print(f"答: {answer['answer']}")

