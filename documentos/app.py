from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

import os


PDF_PATH = "documentos/Rhempregado Tutorial.pdf"
MODELO__LLM = "llama3.2"
MODELO_EMBEDDING = "nomic-embed-text"

#======/CERREGAMENTO DO PDF/=============
print("Carregando PDF...")
loader = PyPDFLoader(PDF_PATH)
documentos = loader.load()
print(f"PDF carregado: {len(documentos)} Páginas")

#====DIVISÓRIA DE ESPAÇOS=====
print("Dividindo em partes menores...")
divisor = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200,
    separators=["\n\n","\n","."," ",""]
)
pedacos = divisor.split_documents(documentos)
print(f"FEITO! Criados {len(pedacos)} pedaços de texto")

#======= BANCO DE DADOS VETORIAL ======
print("Criando banco de memória...")
embeddings = OllamaEmbeddings(model= MODELO_EMBEDDING)
banco_vetorial = Chroma.from_documents(
    documentos = pedacos,
    embedding = embeddings,
    persist_directory="./memoria_agente"
)
print("MEMORIA CRIADA")

#==== CONFIG MODEL IA======
print("Inicializando assistente.../")
llm = Ollama(
    model = MODELO__LLM,
    temperature=0.1
)

#==== INTERAÇÃO COM O AGENTE====
print("\n"+"="*50)
print("AGENTE PRONTO! Faça perguntas sobre o conteúdo de RH empregado")
print("Digite 'sair' para encerrar")
print("="*50+"\n")

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=banco_vetorial.as_retriever()
)

while True:
    pergunta = input("Você: ")

    if pergunta.lower() in ['sair'] :
        print("Até mais!!!")
        break

    if pergunta.strip() =="":
        continue
    print("processando...")
    resposta = qa.invoke(pergunta)
    print(f"Assistente: {resposta['result']}\n")
    