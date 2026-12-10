import utils.session
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.constants import START, END
from langgraph.graph import StateGraph

load_dotenv()

OPENROUTER_API_KEY= os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = os.getenv("OPENROUTER_URL")

web_search_tool = TavilySearch(max_results=4)


class RAGState(TypedDict):
    question: str
    context: str
    is_relevant: bool
    answer: str
    enriched_question: str
    web_results: str

embedding_model = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_URL,
    check_embedding_ctx_length=False,
)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

file_path = "./docs/The_Hundred-Page_Machine_Learning_Book_-_Andriy_Burkov.pdf"
loader = PyPDFLoader(file_path, mode="page")

text_split = text_splitter.split_documents(loader.load())

vector_store = InMemoryVectorStore(embedding=embedding_model)

vector_store.add_documents(documents=text_split)

model = ChatOpenAI(
    model="meta-llama/llama-3.3-70b-instruct",
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_URL
)

def retrieve_context(query: str):
    retrieved_docs = vector_store.similarity_search(query=query, k=4)
    content = "\n\n".join(
        (f"Source: {doc.metadata} \n Content: {doc.page_content}")
        for doc in retrieved_docs
    )

    return content

prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant who provides answers using the provided context.
                Use Only the information from the context to answer.
                If context doesnt have the answer so so"""),
    ("human","Context: \n {context} \n\n Question: {question}")
])

rag_chain = prompt_template | model

def validate_context(question: str, context: str):

    validation_prompt = ChatPromptTemplate.from_messages([
        ("system","""
        You are a strict validator.
        Return Only 'YES' or 'NO'.
        Answer YES if the context contains information
        that can directly answer the question
        """),
        ("human","""
        Question:
        {question}
        
        Context:
        {context}
        """)
    ])

    validation_chain = validation_prompt | model

    result = validation_chain.invoke({
        "question":question,
        "context":context
    })

    return result.content.strip().upper() == "YES"  # Returns True if answer is YES false if NO


def retrieve_node(state:RAGState):
    context = retrieve_context(state["enriched_question"])
    return {"context": context}

def validate_node(state: RAGState):
    is_relavent = validate_context(
        state["question"], state["context"]
    )
    return {"is_relevant":is_relavent}

def answer_node(state:RAGState):
    response = rag_chain.invoke({
        "context": state["context"],
        "question":state["question"]
    })
    return {"answer": response.content}

def enrich_query_node(state:RAGState):

    enrich_prompt = ChatPromptTemplate.from_messages([
        ("system","""
        you rewrite user question to improve document retrieval.
        Make the question more specific and focused.
        Do NOT answer the question.
        """),
        ("human","""
        Original Question: 
        
        {question}
        
        Rewrite the question for better search:
        """)]
    )

    enrich_chain = enrich_prompt | model

    enriched_question = enrich_chain.invoke({
        "question": state["question"]
    })
    return  {"enriched_question": enriched_question.content}

def web_search_node(state:RAGState):
    tavily_response = web_search_tool.invoke({
        "query": state["question"]
    })

    results = tavily_response["results"]

    content = "\n".join(
        [result["content"] for result in results]
    )

    return {"web_results": content}

def web_answer_node(state: RAGState):
    web_answer_prompt = ChatPromptTemplate.from_messages([
        ("system","""
        You answer questions using web search results.
        If the answer is uncertain, say so.
        """),
        ("human","""
        Question: 
        
        {question}
        
        Web Search Results: 
        
        {web_results}
        """)
    ])

    web_answer_chain = web_answer_prompt | model

    response = web_answer_chain.invoke({
        "question": state["question"],
        "web_results": state["web_results"]
    })

    return {"answer": response.content}

def is_relevant_condition(state: RAGState):
    return state["is_relevant"]

graph = StateGraph(RAGState)

graph.add_node("enrich_query_node",enrich_query_node)
graph.add_node("retrieve_node", retrieve_node)
graph.add_node("validate_node", validate_node)
graph.add_node("answer_node", answer_node)
graph.add_node("web_search_node", web_search_node)
graph.add_node("web_answer_node", web_answer_node)

graph.add_edge(START, "enrich_query_node")
graph.add_edge("enrich_query_node", "retrieve_node")
graph.add_edge("retrieve_node", "validate_node")

graph.add_conditional_edges("validate_node", is_relevant_condition,
                            {True: "answer_node",
                             False:"web_search_node"})

graph.add_edge("web_search_node", "web_answer_node")
graph.add_edge("answer_node", END)
graph.add_edge("web_answer_node", END)

adaptive_rag_graph = graph.compile()

while True:
    user_query = input("Enter your question: ")

    resp = adaptive_rag_graph.invoke({
        "question": user_query
    })

    print(resp["answer"])