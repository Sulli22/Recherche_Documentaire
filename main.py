from read_queries import charger_requete,charger_stopWord,charger_donnees,charger_donnees_position
from nltk.stem import PorterStemmer
from bs4 import BeautifulSoup
from corresTheme import corresTheme
from positional_index import positional_index,phrase_position,proximite_position
from tolerance import corriger_mot
charger_stopWord("data/stopwords.txt")
#requetes=charger_requete("data/queries.txt")

data = charger_donnees(["data/AP/AP891216/AP891216"])


#print(data["AP891216-0001"])

#print(charger_donnees_position(["data/AP/AP891216/AP891216"])["AP891216-0001"])

#print(positional_index("search",["data/AP/AP891216/AP891216"]))
#print(phrase_position("Can a bad review",["data/AP/AP891216/AP891216"]))
#print(proximite_position("behind","government",3,["data/AP/AP891216/AP891216"]))
#corresTheme(,requetes)
print(corriger_mot("positionnang",seuil_jaccard=0.35, max_dist=3))