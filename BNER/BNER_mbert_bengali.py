from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# Load tokenizer & model
tokenizer = AutoTokenizer.from_pretrained("sagorsarker/mbert-bengali-ner")
model = AutoModelForTokenClassification.from_pretrained("sagorsarker/mbert-bengali-ner")

# Build NER pipeline
nlp = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# Test with Bangla sentence
text = "ড. মুহাম্মদ ইউনূস নোবেল পুরস্কার পেয়েছেন।"
results = nlp(text)

print("NER Results:")
for r in results:
    print(f"Entity: {r['word']}, Label: {r['entity_group']}, Score: {r['score']:.2f}")
