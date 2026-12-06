from nltk.corpus import words

def charger_lexique_brut(avec_bornes: bool = False) -> list[str]:
  
  mots_bruts = words.words()
  if avec_bornes:
    return [f"${w.lower()}$" for w in mots_bruts if w.isalpha()]
  return [w.lower() for w in mots_bruts if w.isalpha()]



LEXIQUE_BRUT = charger_lexique_brut()


def vocabulaire_corpus(donnees, mots_kgram=None):
    vocab = set()
    if donnees:
        for positions_par_terme in donnees.values():
            if isinstance(positions_par_terme, dict):
              
                vocab.update(positions_par_terme.keys())
    if mots_kgram:
        for ensemble_mots in mots_kgram.values():
            if isinstance(ensemble_mots, (set, list, tuple)):
             
                vocab.update(ensemble_mots)
    return vocab