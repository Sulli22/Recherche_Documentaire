import math
from nltk.stem import PorterStemmer

def tf(mot, documentTexte):
  
  if mot in documentTexte.keys():
     return 1 + math.log10(documentTexte[mot])
  return 0

def dict_idf(donnees):
  nb_docs = len(donnees)
  df = {}
  
  for doc in donnees.values():
    for terme in doc["mots"].keys():
        df[terme] = df.get(terme, 0)+1

  dict_idf = {terme: math.log10(nb_docs/compte) for terme,compte in df.items() if compte>0}

  return  dict_idf

def tfidf(mot, document, donnees, idf_donnees=None, stemmer=None):
  if idf_donnees is None:
     idf_donnees = dict_idf(donnees)
  if stemmer is None:
     stemmer = PorterStemmer()
 
  mot = stemmer.stem(mot.lower())
  return tf(mot, document) * idf_donnees.get(mot, 0)

def tfidf_requete(requete, donnees, idf_donnees=None, stemmer=None):
  if idf_donnees is None:
     idf_donnees = dict_idf(donnees)
  if stemmer is None:
    stemmer = PorterStemmer()
  tfidfRequete = {}

  for mot in requete:
    terme = stemmer.stem(mot.lower())
    if terme not in tfidfRequete.keys():
      tfidfRequete[terme] = tfidf(terme, requete, donnees, idf_donnees, stemmer)

  return tfidfRequete


# Plus le score d'un document est proche de 1 plus il est proche de la requête
def cosine_score(tfidfRequete, donnees, docs_cibles=None,idf_donnees=None):
  if idf_donnees is None:
     idf_donnees = dict_idf(donnees)
  stemmer = PorterStemmer()

  cibles = docs_cibles if docs_cibles is not None else donnees.keys()
  scores = {doc:0 for doc in cibles}

  
  r_norme = sum([poids**2 for mot,poids in tfidfRequete.items()])
  r_norme = math.sqrt(r_norme)

  for doc in cibles:
    texteDoc = donnees[doc]["mots"]
    produitScalaire = 0
    for mot, poidsR in tfidfRequete.items():
      if mot in texteDoc:
          poidsD = tfidf(mot, texteDoc, donnees, idf_donnees=idf_donnees, stemmer=stemmer)
          produitScalaire += poidsR * poidsD

      
    
    d_norme = sum([tfidf(mot, texteDoc, donnees, idf_donnees=idf_donnees, stemmer=stemmer)**2 for mot in texteDoc])
    d_norme = math.sqrt(d_norme)

    if (r_norme>0 and d_norme>0):
      scores[doc] = produitScalaire/(r_norme*d_norme)

  return scores