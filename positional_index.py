from read_queries import charger_donnees_position
from nltk.stem import PorterStemmer

def positional_index(mot,nom_doc):
    stemmer = PorterStemmer()
    terme = stemmer.stem(mot.lower())
    tab=[terme,0]
    donnee=charger_donnees_position(nom_doc)

    for docno,pos in donnee.items():
                    
          if terme in pos:
              positions = pos[terme]
              tab[1] += 1
              tab.append({docno: positions})

    return tab

                    