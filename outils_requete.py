from bs4 import BeautifulSoup

from read_queries import charger_donnees, charger_stopWord, cosine_score, tfidf_requete
from requete import lecture_requete, preparer_requete_tfidf


def charger_textes_docs(fichiers):
    textes = {}
    for fichier in fichiers:
        with open(fichier, "r", encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")
            for doc in soup.find_all("doc"):
                docno = doc.find("docno").get_text(strip=True)
                texte = doc.find("text").get_text(" ", strip=True)
                textes[docno] = texte
    return textes


def recherche_et_classement(requetes, fichiers, bigrammes=None, data_tfidf=None, stop_words=None):
    if data_tfidf is None or bigrammes is None:
        data_tfidf, bigrammes = charger_donnees(fichiers)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")

    # 1. Filtrage booléen / positionnel / tolérant
    docs_par_requete, requetes_expansees = lecture_requete(requetes, bigrammes, fichiers)

    # 2. Classement par score cosinus sur les documents filtrés
    resultats_classes = {}
    for req_id, docs in docs_par_requete.items():
        req_fdist = preparer_requete_tfidf(requetes_expansees[req_id], stop_words)
        vec_req = tfidf_requete(req_fdist, data_tfidf)
        scores = cosine_score(vec_req, data_tfidf)

        classes = [(doc, scores.get(doc, 0.0)) for doc in docs]
        classes.sort(key=lambda item: item[1], reverse=True)
        resultats_classes[req_id] = classes

    return resultats_classes


def top_3_textes(requete_texte, fichiers, data_tfidf=None,bigrammes=None, stop_words=None, textes_docs=None):
    if data_tfidf is None or bigrammes is None:
        data_tfidf, bigrammes = charger_donnees(fichiers)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")
    if textes_docs is None:
        textes_docs = charger_textes_docs(fichiers)
    

    classes = recherche_et_classement(
        {"q": requete_texte},   
        fichiers,
        bigrammes=bigrammes,
        data_tfidf=data_tfidf,
        stop_words=stop_words,
)["q"]

    return [
        {
            "docno": docno,
            "score": score,
            "texte": textes_docs.get(docno, ""),
        }
        for docno, score in classes[:3]
    ]