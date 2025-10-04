import spacy
from spacy.language import Language
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline



# Load HuggingFace BanglaNER model
tokenizer = AutoTokenizer.from_pretrained("sagorsarker/mbert-bengali-ner")
model = AutoModelForTokenClassification.from_pretrained("sagorsarker/mbert-bengali-ner")

#  model.config.id2label = {
#     0: "O",
#     1: "B-PER",
#     2: "I-PER",
#     3: "B-ORG",
#     4: "I-ORG",
#     5: "B-LOC",
#     6: "I-LOC"
# }
# model.config.label2id = {v: k for k, v in model.config.id2label.items()}


ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# Build a blank spaCy pipeline (xx = multilingual)
nlp = spacy.blank("xx")

# Register HuggingFace NER as a spaCy component
@Language.component("hf_ner")
def hf_ner_component(doc):
    results = ner_pipeline(doc.text)
    ents = []
    for r in results:
        start = r["start"]
        end = r["end"]
        label = r["entity_group"]
        span = doc.char_span(start, end, label=label, alignment_mode="contract")
        if span is not None:
            ents.append(span)
    doc.ents = ents
    return doc

# Add the component by name
nlp.add_pipe("hf_ner")

# Test it
sentences = [
    "ড. মুহাম্মদ ইউনূস নোবেল পুরস্কার পেয়েছেন।",
    "তাহসান একজন জনপ্রিয় গায়ক।",
    "ঢাকা বাংলাদেশ এর রাজধানী।",
    "বাংলাদেশ ক্রিকেট বোর্ড একটি সংস্থা।",
    "গুগল একটি বহুজাতিক কোম্পানি।",
    "মেঘনা নদী বাংলাদেশের একটি গুরুত্বপূর্ণ নদী।",
    "আইসিটি মন্ত্রণালয় ডিজিটাল বাংলাদেশ প্রকল্প বাস্তবায়ন করছে।"
]

# Collect outputs
output_lines = []
for text in sentences:
    doc = nlp(text)
    output_lines.append(f"Input: {text}")
    for ent in doc.ents:
        output_lines.append(f"  - {ent.text} ({ent.label_})")
    output_lines.append("")  # Blank line between sentences

# Write to file
with open("BNER_spacy_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))