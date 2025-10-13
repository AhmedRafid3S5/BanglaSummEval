import spacy
from spacy.language import Language
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# Function to merge B- and I- entities
def merge_bio_entities(entities):
    """
    Merge B- (Beginning) and I- (Inside) entities according to BIO tagging with numeric labels.
    LABEL_1 (B-PER) + LABEL_2 (I-PER) -> single PER entity
    LABEL_3 (B-ORG) + LABEL_4 (I-ORG) -> single ORG entity
    LABEL_5 (B-LOC) + LABEL_6 (I-LOC) -> single LOC entity
    """
    # Map numeric labels to entity types
    label_mapping = {
        "LABEL_0": "O",
        "LABEL_1": "B-PER",
        "LABEL_2": "I-PER",
        "LABEL_3": "B-ORG",
        "LABEL_4": "I-ORG",
        "LABEL_5": "B-LOC",
        "LABEL_6": "I-LOC"
    }
    
    # Define which labels should be merged together
    # Format: (Beginning label, Inside label, Entity type)
    merge_rules = [
        ("LABEL_1", "LABEL_2", "PER"),  # B-PER + I-PER
        ("LABEL_3", "LABEL_4", "ORG"),  # B-ORG + I-ORG
        ("LABEL_5", "LABEL_6", "LOC"),  # B-LOC + I-LOC
    ]
    
    merged = []
    i = 0
    
    while i < len(entities):
        current_ent = entities[i]
        current_label = current_ent.label_
        
        # Check if current label is a Beginning tag (odd numbered labels: 1, 3, 5)
        merged_entity = False
        for begin_label, inside_label, entity_type in merge_rules:
            if current_label == begin_label:
                # Start building the merged entity
                merged_text = current_ent.text
                j = i + 1
                
                # Look ahead for consecutive I- tags of the same type
                while j < len(entities) and entities[j].label_ == inside_label:
                    merged_text += " " + entities[j].text
                    j += 1
                
                # Add the merged entity
                merged.append({
                    "text": merged_text,
                    "label": entity_type
                })
                
                # Skip all the entities we just merged
                i = j
                merged_entity = True
                break
        
        if not merged_entity:
            # If not a beginning tag, just add it as is (skip orphan I- tags)
            if current_label not in ["LABEL_2", "LABEL_4", "LABEL_6"]:  # Skip orphan I- tags
                # Get readable label name
                readable_label = label_mapping.get(current_label, current_label)
                merged.append({
                    "text": current_ent.text,
                    "label": readable_label
                })
            i += 1
    
    return merged

def ground_reference_answer(sentences):

  """
  
  sentences = [
    "অক্ষয় তৃতীয়া হল চান্দ্র বৈশাখ মাসের শুক্লাতৃতীয়া অর্থাৎ শুক্লপক্ষের তৃতীয়া তিথি। হিন্দু ও জৈন ধর্মাবলম্বীদের কাছে এটি একটি বিশেষ তাৎপর্যপূর্ণ তিথি। এই শুভদিনে জন্ম নিয়েছিলেন বিষ্ণুর ষষ্ঠ অবতার পরশুরাম। বেদব্যাস ও গণেশ এই দিনে মহাভারত রচনা আরম্ভ করেন। এদিনই সত্য যুগ শেষ হয়ে ত্রেতাযুগের সূচনা হয়। এদিনই রাজা ভগীরথ গঙ্গা দেবীকে মর্ত্যে নিয়ে এসেছিলেন। এদিনই কুবেরের তপস্যায় তুষ্ট হয়ে মহাদেব তাকে অতুল ঐশ্বর্য প্রদান করেন। এদিনই কুবেরের লক্ষ্মী লাভ হয়েছিল বলে এদিন বৈভব-লক্ষ্মীর পূজা করা হয়। \nএদিন থেকেই পুরীধামে জগন্নাথদেবের রথযাত্রা উপলক্ষে রথ নির্মাণ শুরু হয়। অক্ষয় শব্দের অর্থ হল যা ক্ষয়প্রাপ্ত হয় না। বৈদিক বিশ্বাসানুসারে, এই পবিত্র তিথিতে কোন শুভকার্য সম্পন্ন হলে তা অনন্তকাল অক্ষয় হয়ে থাকে। কেদার-বদ্রী-গঙ্গোত্রী-যমুনোত্রীর যে মন্দির ছয়মাস বন্ধ থাকে এইদিনেই তার দ্বার উদ্ঘা ঘাটন হয়। দ্বার খুললেই দেখা যায় সেই অক্ষয়দীপ যা ছয়মাস আগে জ্বালিয়ে আসা হয়েছিল।",
    "ড. মুহাম্মদ ইউনূস নোবেল পুরস্কার পেয়েছেন।",
    "ঢাকা বাংলাদেশ এর রাজধানী।",
    "বাংলাদেশ ক্রিকেট বোর্ড একটি সংস্থা।",
]

returns a list of NER as answers
  """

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

  output_lines = []
  for text in sentences:
      doc = nlp(text)
     
      # Filter out entities with label "LABEL_0" (O tag - not a named entity)
      filtered_entities = [ent for ent in doc.ents if ent.label_ != "LABEL_0"]
      
      # Merge entities before printing
      merged_entities = merge_bio_entities(filtered_entities)
      
      for ent in merged_entities:
          output_lines.append(f"{ent['text']}")
  
  return (output_lines)


# Example usage
if __name__ == "__main__":
  sentences = [
      "ড. মুহাম্মদ ইউনূস নোবেল পুরস্কার পেয়েছেন।",
      "তাহসান একজন জনপ্রিয় গায়ক।",
      "ঢাকা বাংলাদেশ এর রাজধানী।",
      "বাংলাদেশ ক্রিকেট বোর্ড একটি সংস্থা।",
      "গুগল একটি বহুজাতিক কোম্পানি।",
      "মেঘনা নদী বাংলাদেশের একটি গুরুত্বপূর্ণ নদী।",
      "আইসিটি মন্ত্রণালয় ডিজিটাল বাংলাদেশ প্রকল্প বাস্তবায়ন করছে।"
  ]

  output_lines = ground_reference_answer(sentences)
  print(output_lines)