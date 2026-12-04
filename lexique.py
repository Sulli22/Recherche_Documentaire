from nltk.corpus import words

def charger_lexique_brut(avec_bornes: bool = False) -> list[str]:
  
  mots_bruts = words.words()
  if avec_bornes:
    return [f"${w.lower()}$" for w in mots_bruts if w.isalpha()]
  return [w.lower() for w in mots_bruts if w.isalpha()]



LEXIQUE_BRUT = charger_lexique_brut()