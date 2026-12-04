from read_queries import (
    charger_donnees,
    charger_donnees_position,
    charger_requete,
    charger_stopWord,
)
from outils_requete import top_3_textes
from requete import lecture_requete

fichiers = ["data/AP/AP891216/AP891216"]
top3 = top_3_textes("goverment AND officals", fichiers)

for item in top3:
    print(f"{item['docno']} ({item['score']:.4f}) : {item['texte'][:200]}...")

fichiers = ["data/AP/AP891216/AP891216"]
requetes = {"1": "* AND gover* OR polic*AND*ment"}

print(lecture_requete(requetes, fichiers))

