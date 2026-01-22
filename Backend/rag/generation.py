from transformers import pipeline

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

class Generator:
    def __init__(self, model_path="C:\\Users\\Asande Zikalala\\Downloads\\Models\\fine_tuned_model (2)\\google\\flan-t5-baseFinnedTuNNED2\\"):
        """
        model_path: local path to your fine-tuned T5/FLAN model
        """
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path)

        self.generator = pipeline(
            "text2text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if self.model.device.type == 'cuda' else -1
        )

        self.MAX_TOKENS = 512  # truncate using tokenizer

    def generate(self, question, context):
        # Tokenizer-based truncation
        inputs = self.tokenizer(
            f"Context: {context}\n\nQuestion: {question}\nAnswer:",
            truncation=True,
            max_length=self.MAX_TOKENS,
            return_tensors="pt"
        )
        output = self.model.generate(
            **inputs,
            max_length=self.MAX_TOKENS,
            do_sample=False
        )
        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return answer
