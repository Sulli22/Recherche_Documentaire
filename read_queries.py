
from nltk.stem import PorterStemmer
from nltk.probability import FreqDist
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
from bs4 import BeautifulSoup
import string
import math 


def charger_requete(nom_fichier):
    tab = {}

    with open(nom_fichier, "r", encoding="utf-8") as f:
        for ligne in f:
            lg = ligne.strip()
            if not lg:
                continue

            # Supprime les guillemets éventuels et découpe
           
            mots = lg.split()

            query_id = mots[0].replace(".", "")
            requete = " ".join(mots[1:])  # Requête complète en une seule chaîne

            tab[query_id] = requete

    return tab

    

def charger_stopWord(nom_fichier):
    tab=set(stopwords.words("english"))

    with open(nom_fichier, 'r') as f:
      lignes = f.readlines() 

      for ligne in lignes:
        tab.add(ligne.strip())

      for ponctuation in string.punctuation:
         tab.add(ponctuation)

    return tab


def charger_stemp(nom_fichier):
    tab=[]
    with open(nom_fichier, 'r') as f:
      lignes = f.readlines() 

      for ligne in lignes:
        cont=ligne.strip().split()
        aux=[]
        aux.append(cont[0])
        aux.append(cont[2])
        
        tab.append(aux)

    return tab


def charger_donnees(fichiers):
  stemmer = PorterStemmer()
  donnees = {}
  motsKgram = {}
  stopW = charger_stopWord("data/stopwords.txt")
  stopW = [stemmer.stem(word) for word in stopW]
  for fichier in fichiers:
     with open(fichier, 'r') as f:
        contenu = BeautifulSoup(f.read(), "html.parser")
    
        for doc in contenu.find_all("doc"):
          docno = doc.find("docno").get_text(strip=True)
          liste_textes = []
          textes = doc.find_all("text")
          fdist = FreqDist()
          for texte in textes:
            val_texte = texte.get_text()
            liste_textes.append(val_texte)
            val_texte = word_tokenize(val_texte)
            
            for mot in val_texte:
              mot = mot.lower()
              mot_clean = mot.lower()
              terme = stemmer.stem(mot)
              if terme.lower() not in stopW:
                terme = stemmer.stem(mot)
                fdist[terme] += 1
               
                for bigramme in ngrams(mot_clean, 2, pad_right=True, pad_left=True, left_pad_symbol="$", right_pad_symbol="$"):
                    if (bigramme not in motsKgram.keys()):
                      motsKgram[bigramme] = set()
                    motsKgram[bigramme].add(mot_clean)
          donnees[docno] = {"mots":fdist, "textes":liste_textes}

  return donnees, motsKgram


def charger_donnees_position(fichiers):
  stemmer = PorterStemmer()
  donnees = {}

  for fichier in fichiers:
     with open(fichier, 'r') as f:
        contenu = BeautifulSoup(f.read(), "html.parser")
    
        for doc in contenu.find_all("doc"):
          docno = doc.find("docno").get_text(strip=True)
    
          textes = doc.find_all("text")
          positions_par_terme = {}
          nb_mots_texte_prec = 0
          for i in range(0, len(textes)):
            texte = textes[i].get_text()
            texte = word_tokenize(texte)
             
            for pos, mot in enumerate(texte):
              mot_clean = mot.lower()
              
              terme = stemmer.stem(mot_clean)
              # Le i*50 est choisit simplement pour avoir un assez grand écart entre les termes des textes
              # Permet de ne pas avoir des termes dans des textes différents vu comme étant proches
              positions_par_terme.setdefault(terme, []).append(pos+nb_mots_texte_prec+i*50)
            # Permet d'éviter d'avoir des termes de différents textes d'un document à la même position
            nb_mots_texte_prec += len(texte)

          donnees[docno] = positions_par_terme
          

  return donnees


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
 
  mot = stemmer.stem(mot).lower()
  return tf(mot, document) * idf_donnees.get(mot, 0)

def tfidf_requete(requete, donnees, idf_donnees=None):
  if idf_donnees is None:
     idf_donnees = dict_idf(donnees)
  stemmer = PorterStemmer()
  tfidfRequete = {}

  for mot in requete:
    if mot not in tfidfRequete.keys():
      tfidfRequete[mot] = tfidf(mot, requete, donnees, idf_donnees, stemmer)

  return tfidfRequete


# Plus le score d'un document est proche de 1 plus il est proche de la requête
def cosine_score(tfidfRequete, donnees, docs_cibles=None,idf_donnees=None):
  if idf_donnees is None:
     idf_donnees = dict_idf(donnees)
  stemmer = PorterStemmer()
  cibles = docs_cibles if docs_cibles is not None else donnees.keys()
  scores = {doc:0 for doc in cibles}

  
  qNorme = sum([poids**2 for mot,poids in tfidfRequete.items()])
  qNorme = math.sqrt(qNorme)

  for doc in cibles:
    texteDoc = donnees[doc]["mots"]
    produitScalaire = 0
    for mot, poidsQ in tfidfRequete.items():
      if mot in texteDoc:
          poidsD = tfidf(mot, texteDoc, donnees, idf_donnees=idf_donnees, stemmer=stemmer)
          produitScalaire += poidsQ * poidsD

      
    
    dNorme = sum([tfidf(mot, texteDoc, donnees, idf_donnees=idf_donnees, stemmer=stemmer)**2 for mot in texteDoc])
    dNorme = math.sqrt(dNorme)

    if (qNorme>0 and dNorme>0):
      scores[doc] = produitScalaire/(qNorme*dNorme)

  return scores
     
    




