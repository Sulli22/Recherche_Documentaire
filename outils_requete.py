from read_queries import charger_donnees,charger_donnees_position, charger_stopWord, cosine_score, tfidf_requete
from requete import lecture_requete, preparer_requete_tfidf


def charger_textes_docs(data):
    textes = {}
    for docno in data.keys():
        liste_textes = data[docno]["textes"]
        chaine_textes = "{"
        for i in range(0, len(liste_textes)):
            chaine_textes += f"\n Texte {i+1} : {liste_textes[i]}"

        
        textes[docno] = chaine_textes

    return textes


def recherche_et_classement(requetes, fichiers, bigrammes=None, data_tfidf=None, stop_words=None, donnees_position=None):
    if data_tfidf is None or bigrammes is None:
        data_tfidf, bigrammes = charger_donnees(fichiers)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")
    if donnees_position is None:
        donnees_position = charger_donnees_position(fichiers)

    # 1. Filtrage booléen / positionnel / tolérant
    docs_par_requete, requetes_expansees = lecture_requete(requetes, bigrammes, fichiers, donnees_globales=donnees_position, stop_words=stop_words)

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


def top_3_textes(requete_texte, fichiers, data_tfidf=None,bigrammes=None, stop_words=None, textes_docs=None, donnees_position=None):
    if data_tfidf is None or bigrammes is None:
        data_tfidf, bigrammes = charger_donnees(fichiers)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")
    if textes_docs is None:
        textes_docs = charger_textes_docs(data_tfidf)
    if donnees_position is None:
        donnees_position = charger_donnees_position(fichiers)
    

    classes = recherche_et_classement(
        {"q": requete_texte},   
        fichiers,
        bigrammes=bigrammes,
        data_tfidf=data_tfidf,
        stop_words=stop_words,
        donnees_position=donnees_position,
)["q"]

    return [
        {
            "docno": docno,
            "score": score,
            "texte": textes_docs.get(docno, ""),
        }
        for docno, score in classes[:3]
    ]