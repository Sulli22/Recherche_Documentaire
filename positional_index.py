from read_queries import charger_donnees_position
from nltk.stem import PorterStemmer

def positional_index(mot, donnees):
    stemmer = PorterStemmer()
    terme = stemmer.stem(mot.lower())
   
    postings = {}
    nb_docs = 0

    for docno, pos in donnees.items():
        if terme in pos:
            nb_docs += 1
            postings[docno] = pos[terme]


    return {"mot":terme, "nb_docs": nb_docs, "docs": postings}



def phrase_position(phrase, nom_doc):
    mots_aux = phrase.split()
    donnees,_ = charger_donnees_position(nom_doc)
       
    mots=[]
    if not mots_aux:
        return []
    
    stemmer = PorterStemmer()
    mots = [stemmer.stem(j.lower()) for j in mots_aux]

    
    index_mots = [positional_index(mot, donnees)["docs"] for mot in mots]

   
    docs_communs = list(index_mots[0].keys())
    for postings in index_mots[1:]:
        docs_communs = [doc for doc in docs_communs if doc in postings]

    resultats = []

   
    for docno in docs_communs:
        positions_premier_mot = index_mots[0][docno]

        for pos_debut in positions_premier_mot:
            trouve = True
            for offset in range(1, len(mots)):
                positions_mot_suivant = index_mots[offset][docno]
                if (pos_debut + offset) not in positions_mot_suivant:
                    trouve = False
                    break

            if trouve:
                resultats.append(docno)
                break  

    return resultats
              

               
def  proximite_position(a,b,ecart,nom_doc):

    
        
     stemmer = PorterStemmer()
     donnees,_ = charger_donnees_position(nom_doc)
     mots = [stemmer.stem(a.lower()),stemmer.stem(b.lower())]
    
        
     index_mots = [positional_index(mot, donnees)["docs"] for mot in mots]
    
       
     docs_communs = list(index_mots[0].keys())
     for postings in index_mots[1:]:
          docs_communs = [doc for doc in docs_communs if doc in postings]
    
     resultats = []
    
       
     for docno in docs_communs:
          positions_premier_mot = index_mots[0][docno]
          positions_deuxieme_mot= index_mots[1][docno]
          print(positions_premier_mot)
          print(positions_deuxieme_mot)
          for pos_debut in positions_premier_mot:
              
              
              
              tr=True
              for i in range (0,ecart+1):
            
                if (pos_debut+i) not in positions_deuxieme_mot and (pos_debut-i) not in positions_deuxieme_mot:
                            tr = False
                            
                else:
                    tr=True
                    break
            
                  
              if tr:

                resultats.append(docno)
                break  
              



   
     return resultats
                  
    

          
     

