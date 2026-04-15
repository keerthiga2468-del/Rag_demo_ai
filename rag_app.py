import streamlit as st

import os
from dotenv import load_dotenv
load_dotenv()
import google.generativeai as genai
from PyPDF2 import PdfReader as PDFReader # to read the pdf file

from langchain_huggingface import HuggingFaceEmbeddings # to get embedding model
from langchain_core.documents import Document # to store text and metadata
from langchain_text_splitters import CharacterTextSplitter # to split large paragraph into text into chunks
from langchain_community.vectorstores import FAISS # to store the embeddings data form the given document for similarities

key = os.getenv('GOOGLE_API_KEY')
genai.configure(api_key=key)

model = genai.GenerativeModel('gemini-2.5-flash-lite') 


def load_embeddings():
    # Load the embedding model
    return HuggingFaceEmbeddings(model_name = 'all-MiniLM-L6-v2')
with st.spinner('loading embedding model...'):
    embedding_model = load_embeddings()

st.set_page_config("RAG Demo", page_icon = '🤖', layout="wide")
st.title("RAG Assisstant :blue[Using Embedding an LLM] 📚💻✍🏼📓")
st.subheader(':green[Your Intelligent Document Assistant ֎🇦🇮]')
uploaded_file = st.file_uploader("Upload a document here in PDF format...")
if uploaded_file:
    pdf = PDFReader(uploaded_file)
    
    raw_text = ''
    for page in pdf.pages:
        raw_text += page.extract_text()
        
    if raw_text.strip():
        # remove spaces and check whether have text data
        # and ensures that given raw_text is not empty
        
        
        doc = Document(page_content=raw_text)
        # to get content of the document in the given pdf and metadata
        
        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap= 200)
        # max char in each chunk is 1000 and overlap to maintain the relation between context = 200
        
        chunk_text = splitter.split_documents([doc])
        # splits the data in documnet into multiple smaller chunks of text
        
        text = [i.page_content for i in chunk_text]
        # to get data as list of smaller text
        
        vector_db = FAISS.from_texts(text, embedding_model)
        retrieve = vector_db.as_retriever()
        # it creates a search tool to find the relevant chunks
        
        st.success("Document uploaded and processed successfully!✅ You can now ask questions about the content.❓")
        query  = st.text_input('Ask me a question about the document ❓')
        if query:
            with st.chat_message("human"):
                with st.spinner('Analysing the document...⏳'):
                    
                    relevant_data = retrieve.invoke(query)
                    # invoke the embedding model and search the similar chunk in FAISS for the query
                    content = '\n\n'.join([i.page_content for i in relevant_data])
                    prompt = f'''
                    you are an AI expert. Use the generateed content {content} to answer the query
                    {query}. If you are not sure with the answer,say "I have  no content related to this question.
                    Please ask relevant query to answer the question."
                    
                    Result in bullet points.
                    '''
                    response = model.generate_content(prompt)
                    st.markdown(f" ## :green[Results ]")
                    st.write(response.text)
    else:
        st.warning('Drop the file in PDF format with text content.⚠️')                
            
                

       
        
        
        
        
        
                    