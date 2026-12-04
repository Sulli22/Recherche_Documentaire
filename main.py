from read_queries import charger_requete,charger_stopWord,charger_donnees, tfidf, charger_donnees_position, tf, idf
from nltk.stem import PorterStemmer
from bs4 import BeautifulSoup
from positional_index import positional_index

charger_stopWord("data/stopwords.txt")
#print(charger_requete("data/queries.txt"))
data,bigrammes = charger_donnees_position(["data/AP/AP891216/AP891216"])

pos = positional_index("opposit", data)
requetes = charger_requete("data/queries.txt")
print(requetes)
#doc = data["AP891216-0001"]
#print(idf("opposit", data))
lg = "\"sqdqsddsqdqs dzDSQDSQ\""
print(lg.split("\""))


