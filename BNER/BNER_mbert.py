from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

def extract_bangla_entities(text):
    tokenizer = AutoTokenizer.from_pretrained("sagorsarker/mbert-bengali-ner")
    model = AutoModelForTokenClassification.from_pretrained("sagorsarker/mbert-bengali-ner")
    nlp = pipeline("ner", model=model, tokenizer=tokenizer, grouped_entities=True)
    ner_results = nlp(text)
    unique_entities = {}
    for entity in ner_results:
        entity_type = entity['entity_group']
        entity_text = entity['word']
        if entity_type not in unique_entities:
            unique_entities[entity_type] = set()
        unique_entities[entity_type].add(entity_text)
    return {entity_type: list(entities) for entity_type, entities in unique_entities.items()}

bangla_text = "আমি জাহিদ এবং আমি ঢাকায় বাস করেন। রবীন্দ্রনাথ ঠাকুর কলকাতায় জন্মগ্রহণ করেন।"
entities = extract_bangla_entities(bangla_text)

# Write output to a .txt file
with open("BNER_mbert_output.txt", "w", encoding="utf-8") as f:
    f.write(str(entities))