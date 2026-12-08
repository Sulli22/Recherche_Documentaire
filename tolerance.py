
import nltk

from nltk.metrics import edit_distance
from nltk.util import ngrams
from lexique import LEXIQUE_BRUT



def n_grams(mot: str, n: int = 3, bornes: bool = True):
  texte = f"${mot.lower()}$" if bornes else mot.lower()
  grams = set()
  for gram in ngrams(texte, n):
    grams.add(gram)
  return grams


def sim_jaccard(grams_a: list, grams_b: list):
  if not grams_a and not grams_b:
    return 0.0

  inter = [g for g in grams_a if g in grams_b]

  union = list(grams_a)
  for g in grams_b:
    if g not in union:
      union.append(g)

  if not union:
    return 0.0

  return len(inter) / len(union)


def gram_commun(grams_a: list, grams_b: list):
  for g in grams_a:
    if g in grams_b:
      return True
  return False

def prep_index_liste(lexique: list[str], n: int = 3):
  index_liste = []
  for mot in lexique:
    index_liste.append([mot, n_grams(mot, n=n)])
  return index_liste


LEXIQUE = LEXIQUE_BRUT
INDEX_GRAMS = prep_index_liste(LEXIQUE, n=3)


def corriger_mot(mot: str,lexique: list[str] = LEXIQUE,index_grams: list = INDEX_GRAMS,n: int = 3,seuil_min: float = 0.35,max_dist: int = 2) :
  mot = mot.lower()
  if mot in lexique:
    return mot

  g_m = n_grams(mot, n=n)
  if not g_m:
    return mot

  best = []
  for cand, g_c in index_grams:
    if abs(len(cand) - len(mot)) > max_dist:
            continue
    
    if not gram_commun(g_m, g_c):
      continue

    sim = sim_jaccard(g_m, g_c)
    if sim >= seuil_min:
      dist = edit_distance(mot, cand)

      
      if dist <= max_dist:
        best.append((cand, dist, -sim))

  if not best:
    return mot

  best.sort(key=lambda x: (x[1], x[2]))
  return best[0][0]