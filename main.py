from outils_requete import recherche_et_classement, top_3_textes
from read_queries import charger_donnees, charger_stopWord, charger_donnees_position
from requete import corriger_texte_requete, joker, lecture_requete
import os

chemin = "data/AP"

contenu = os.listdir(chemin)

print(contenu)