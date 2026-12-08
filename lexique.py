from nltk.corpus import words

def charger_lexique_brut(bornes: bool = False) -> list[str]:
  
  mots_bruts = words.words()
  if bornes:
    return [f"${w.lower()}$" for w in mots_bruts if w.isalpha()]
  return [w.lower() for w in mots_bruts if w.isalpha()]



LEXIQUE_BRUT = charger_lexique_brut()


def vocabulaire_corpus(donnees, mots_kgram=None):
    vocab = set()
    if donnees:
        for term_pos in donnees.values():
            if isinstance(term_pos, dict):
              
                vocab.update(term_pos.keys())
    if mots_kgram:
        for mot_ens in mots_kgram.values():
            if isinstance(mot_ens, (set, list, tuple)):
             
                vocab.update(mot_ens)
    return vocab