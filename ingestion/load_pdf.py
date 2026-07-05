from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/medical_book.pdf")
documents = loader.load()

print(f"Total pages loaded: {len(documents)}")
