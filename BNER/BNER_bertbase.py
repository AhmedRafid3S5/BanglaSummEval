from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

def extract_bangla_entities_mbert(text):
    tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    model = AutoModelForTokenClassification.from_pretrained("Davlan/bert-base-multilingual-cased-ner-hrl")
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
entities = extract_bangla_entities_mbert(bangla_text)
print(entities)