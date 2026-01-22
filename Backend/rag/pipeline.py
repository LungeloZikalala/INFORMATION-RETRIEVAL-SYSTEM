from .retrieval import Retriever
from .generation import Generator

class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator()

    def run(self, question):
        context_docs = self.retriever.retrieve(question)
        context = " ".join(context_docs)
        return self.generator.generate(question, context)
