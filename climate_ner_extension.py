import spacy
from spacy.pipeline import EntityRuler
import pandas as pd
from spacy.training import Example

def get_climate_patterns():
    """
    Defines 10 patterns across at least 3 custom entity types.
    Covers at least 8 distinct concepts.
    """
    patterns = [
        # CLIMATE_EVENT (3 entries, 2 concepts)
        {"label": "CLIMATE_EVENT", "pattern": [{"ORTH": "COP"}, {"IS_DIGIT": True}]},
        {"label": "CLIMATE_EVENT", "pattern": "COP28"}, # Token-level entry for same concept
        {"label": "CLIMATE_EVENT", "pattern": "United Nations Climate Change Conference"},
        
        # AGREEMENT / POLICY (4 entries, 4 concepts)
        {"label": "AGREEMENT", "pattern": "Paris Agreement"},
        {"label": "AGREEMENT", "pattern": [{"LOWER": "kyoto"}, {"LOWER": "protocol"}]},
        {"label": "POLICY", "pattern": [{"LOWER": "european"}, {"LOWER": "green"}, {"LOWER": "deal"}]},
        {"label": "POLICY", "pattern": "Inflation Reduction Act"},
        
        # REPORT (2 entries, 1 concept)
        {"label": "REPORT", "pattern": "IPCC AR6"},
        {"label": "REPORT", "pattern": [{"LOWER": "sixth"}, {"LOWER": "assessment"}, {"LOWER": "report"}]},
        
        # THRESHOLD (1 entry, 1 concept)
        {"label": "THRESHOLD", "pattern": [{"TEXT": {"REGEX": "^[1-2](\\.[0-5])?°C$"}}, {"LOWER": "target"}]}
    ]
    return patterns

def evaluate_pipeline(nlp, gold_df):
    """
    Evaluates the model on overlapping standard labels only.
    """
    standard_labels = {"ORG", "GPE", "DATE", "LAW", "MONEY", "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"}
    examples = []
    
    for _, row in gold_df.iterrows():
        doc = nlp.make_doc(row['text'])
        # Assuming gold_entities.csv has start, end, label columns
        # Filter gold entities to include only standard labels
        gold_ents = [ent for ent in row['entities'] if ent[2] in standard_labels]
        example = Example.from_dict(doc, {"entities": gold_ents})
        examples.append(example)
    
    return nlp.evaluate(examples)

def main():
    # Load base model
    nlp = spacy.load("en_core_web_sm")
    patterns = get_climate_patterns()

    # --- Test Position: BEFORE NER ---
    nlp_before = spacy.load("en_core_web_sm")
    ruler_before = nlp_before.add_pipe("entity_ruler", before="ner")
    ruler_before.add_patterns(patterns)
    
    # --- Test Position: AFTER NER ---
    nlp_after = spacy.load("en_core_web_sm")
    ruler_after = nlp_after.add_pipe("entity_ruler", after="ner")
    ruler_after.add_patterns(patterns)

    # Test sentence
    text = "The Paris Agreement discussed at COP28 aims for a 1.5°C target."
    
    print("--- Results with Ruler BEFORE NER ---")
    print([(ent.text, ent.label_) for ent in nlp_before(text).ents])
    
    print("\n--- Results with Ruler AFTER NER ---")
    print([(ent.text, ent.label_) for ent in nlp_after(text).ents])

if __name__ == "__main__":
    main()