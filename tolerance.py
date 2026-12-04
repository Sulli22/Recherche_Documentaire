
import nltk

from nltk.metrics import edit_distance
from nltk.util import ngrams
from lexique import LEXIQUE_BRUT



def n_grams(mot: str, n: int = 3, bornes: bool = True):
  texte = f"${mot.lower()}$" if bornes else mot.lower()
  grams = []
  for gram in ngrams(texte, n):
    if gram not in grams:
      grams.append(gram)
  return grams


def similarite_jaccard(grams_a: list, grams_b: list) -> float:
  if not grams_a and not grams_b:
    return 0.0

  intersection = [g for g in grams_a if g in grams_b]

  union = list(grams_a)
  for g in grams_b:
    if g not in union:
      union.append(g)

  if not union:
    return 0.0

  return len(intersection) / len(union)


def a_gramme_commun(grams_a: list, grams_b: list):
  for g in grams_a:
    if g in grams_b:
      return True
  return False

def preparer_index_liste(lexique: list[str], n: int = 3):
  index_liste = []
  for mot in lexique:
    index_liste.append([mot, n_grams(mot, n=n)])
  return index_liste


LEXIQUE = LEXIQUE_BRUT
INDEX_GRAMS = preparer_index_liste(LEXIQUE, n=3)


def corriger_mot(mot: str,lexique: list[str] = LEXIQUE,index_grams: list = INDEX_GRAMS,n: int = 3,seuil_jaccard: float = 0.35,max_dist: int = 2) :
  mot = mot.lower()
  if mot in lexique:
    return mot

  grams_mot = n_grams(mot, n=n)
  if not grams_mot:
    return mot

  meilleurs = []
  for cand, grams_cand in index_grams:
    if abs(len(cand) - len(mot)) > max_dist:
            continue
    if not a_gramme_commun(grams_mot, grams_cand):
      continue

    sim = similarite_jaccard(grams_mot, grams_cand)
    if sim >= seuil_jaccard:
      dist = edit_distance(mot, cand)

      
      if dist <= max_dist:
        meilleurs.append((cand, dist, -sim))

  if not meilleurs:
    return mot

  meilleurs.sort(key=lambda x: (x[1], x[2]))
  return meilleurs[0][0]