from flask import Flask, render_template, request
from outils_requete import top_3_documents, charger_textes_docs
from chargements import charger_donnees,charger_donnees_position, charger_stopWord
from modele_vectoriel import dict_idf
import os
app = Flask(__name__)

chemin = "data/AP/"
fichiers = os.listdir(chemin)

fichiers = [chemin+fichier for fichier in fichiers]

donnees, bigrammes = charger_donnees(fichiers)  
donnees_position = charger_donnees_position(fichiers)
textes_doc = charger_textes_docs(donnees)
stopWords = charger_stopWord("data/stopwords.txt")
idf_donnees = dict_idf(donnees)

@app.route('/', methods=['GET'])
def recherche():
    requete = request.args.get("q", "").strip()
    if not requete:
        return render_template("index.html", requete="", resultat=[])
    resultat = top_3_documents(requete, fichiers, donnees, bigrammes, stopWords, textes_doc, donnees_position=donnees_position, idf_donnees=idf_donnees)
    return render_template("index.html",requete=requete, resultat=resultat)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)