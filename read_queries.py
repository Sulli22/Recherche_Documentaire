
from nltk.stem import PorterStemmer
from nltk.probability import FreqDist
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from bs4 import BeautifulSoup
import string
import math 


def charger_requete(nom_fichier):
    stemmer = PorterStemmer()
    tab={}
    stopW=charger_stopWord("data/stopwords.txt")
    with open(nom_fichier, 'r') as f:
      lignes = f.readlines() 

      for ligne in lignes:
        lg = ligne.strip()
        lgSplit = lg.split("\"")
        lgSplit = lgSplit.remove()
        for i in range(0,len(lgSplit), 2):
           mots = lgSplit[i].split()
           id = mots[0].replace(".","")
           motsId = []
           for j in range(1, len(mots)):
              motsId.append(mots[j])
            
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
  stopW = charger_stopWord("data/stopwords.txt")
  stopW = [stemmer.stem(word) for word in stopW]
  for fichier in fichiers:
     with open(fichier, 'r') as f:
        contenu = BeautifulSoup(f.read(), "html.parser")
    
        for doc in contenu.find_all("doc"):
          docno = doc.find("docno").get_text(strip=True)
    
          texte = doc.find("text").get_text()
      
          texte = word_tokenize(texte)
          
          fdist = FreqDist()
          for mot in texte:
            mot = stemmer.stem(mot)
            if mot.lower() not in stopW:
              fdist[stemmer.stem(mot).lower()] += 1
          donnees[docno] = {"texte":fdist}

  return donnees


def charger_donnees_position(fichiers):
  stemmer = PorterStemmer()
  donnees = {}
  motsKgram = {}


  for fichier in fichiers:
     with open(fichier, 'r') as f:
        contenu = BeautifulSoup(f.read(), "html.parser")
    
        for doc in contenu.find_all("doc"):
          docno = doc.find("docno").get_text(strip=True)
    
          texte = doc.find("text").get_text()

          texte = word_tokenize(texte)
          positions_par_terme = {}
          for pos, mot in enumerate(texte):
              mot_clean = mot.lower()
            
              terme = stemmer.stem(mot_clean)

              
              motAux = "$"+mot_clean+"$"
              if len(motAux)>=2:
                 for i in range(len(motAux)-1):
                    bigramme = motAux[i:i+2]
                    if (bigramme not in motsKgram.keys()):
                       motsKgram[bigramme] = set()
                    motsKgram[bigramme].add(mot_clean)


              positions_par_terme.setdefault(terme, []).append(pos)

          donnees[docno] = positions_par_terme
          

  return donnees, motsKgram


def tf(mot, documentTexte):
  
  if mot in documentTexte.keys():
     return 1 + math.log10(documentTexte[mot])
  return 0

def idf(mot, donnees):
  compteur = 0
  for doc in donnees.keys():
     
     if mot in donnees[doc]["texte"].keys():
      compteur += 1
  if compteur == 0:
    return 0

  return math.log10(len(donnees.keys())/compteur)

def tfidf(mot, document, donnees):
  stemmer = PorterStemmer()
  mot = mot.lower()
  mot = stemmer.stem(mot)
  return tf(mot, document) * idf(mot, donnees)

def tfidf_requete(requete, donnees):
  tfidfRequete = {}
  for mot in requete:
    if mot not in tfidfRequete.keys():
      tfidfRequete[mot] = tfidf(mot, requete, donnees)

  return tfidfRequete

# Plus le score d'un document est proche de 1 plus il est proche de la requête
def cosine_score(tfidfRequete, donnees):
  scores = {doc:0 for doc in donnees.keys()}

  
  qNorme = sum([poids**2 for mot,poids in tfidfRequete.items()])
  qNorme = math.sqrt(qNorme)

  for doc in donnees.keys():
    texteDoc = donnees[doc]["texte"]
    produitScalaire = 0
    for mot, poidsQ in tfidfRequete.items():
      if (mot in texteDoc):
          poidsD = tfidf(mot, texteDoc, donnees)
          produitScalaire += poidsQ * poidsD

      

    dNorme = sum([tfidf(mot, texteDoc, donnees)**2 for mot in texteDoc])
    dNorme = math.sqrt(dNorme)
    if (qNorme>0 and dNorme>0):
      scores[doc] = produitScalaire/(qNorme*dNorme)

  return scores
     
    


