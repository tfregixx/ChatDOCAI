import sys, time, faulthandler
faulthandler.dump_traceback_later(30, repeat=True)
t = time.time()
def p(s): print(f'[{time.time()-t:6.1f}s] {s}', flush=True)
p(sys.executable)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
docs = PyPDFLoader('test_pdfs/AI_Notes_1MB.pdf').load(); p(f'pages={len(docs)}')
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs); p(f'chunks={len(chunks)}')
from langchain_community.embeddings import HuggingFaceEmbeddings
emb = HuggingFaceEmbeddings(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'); p('model ready')
vecs = emb.embed_documents([c.page_content for c in chunks]); p(f'embedded {len(vecs)} chunks')
import faiss; p('faiss imported')
from langchain_community.vectorstores import FAISS
db = FAISS.from_documents(chunks, emb); p('FAISS index built')
r = db.similarity_search('What is the difference between AI, Machine Learning and Deep Learning?', k=3); p(f'retrieved {len(r)}')
print(r[0].page_content[:150])
