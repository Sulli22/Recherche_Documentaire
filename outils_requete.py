from chargements import charger_donnees,charger_donnees_position, charger_stopWord
from modele_vectoriel import cosine_score, tfidf_requete, dict_idf
from requete import lecture_requete, preparer_requete_tfidf


def charger_textes_docs(donnnees):
    textes = {}
    for docno in donnnees.keys():
        liste_textes = donnnees[docno]["textes"]
        chaine_textes = "{"
        for i in range(0, len(liste_textes)):
            chaine_textes += f"\n Texte {i+1} : {liste_textes[i]}"

        textes[docno] = chaine_textes

    return textes


def recherche_et_classement(requetes, fichiers, bigrammes=None, donnees=None, stop_words=None, donnees_position=None, idf_donnees=None):
    if donnees is None or bigrammes is None:
        donnees, bigrammes = charger_donnees(fichiers)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")
    if donnees_position is None:
        donnees_position = charger_donnees_position(fichiers)
    if idf_donnees is None:
        idf_donnees = dict_idf(donnees)

    # 1. Filtrage booléen / positionnel / tolérant
    docs_par_requete, requetes_expansees = lecture_requete(requetes, bigrammes, fichiers, donnees_globales=donnees_position, stop_words=stop_words)

    # 2. Classement par score cosinus sur les documents filtrés
    resultats_classes = {}
    for req_id, docs in docs_par_requete.items():
        req_fdist = preparer_requete_tfidf(requetes_expansees[req_id], stop_words)
        vec_req = tfidf_requete(req_fdist, donnees)
        scores = cosine_score(vec_req, donnees, docs_cibles=docs, idf_donnees=idf_donnees)

        classes = [(doc, scores.get(doc, 0.0)) for doc in docs]
        classes.sort(key=lambda item: item[1], reverse=True)
        resultats_classes[req_id] = classes

    return resultats_classes


def top_3_documents(requete_texte, fichiers, donnees=None,bigrammes=None, stop_words=None, textes_docs=None, donnees_position=None, idf_donnees=None):
    if donnees is None or bigrammes is None:
        donnees, bigrammes = charger_donnees(fichiers)
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")
    if textes_docs is None:
        textes_docs = charger_textes_docs(donnees)
    if donnees_position is None:
        donnees_position = charger_donnees_position(fichiers)
    if idf_donnees is None:
        idf_donnees = dict_idf(donnees)
    

    classes = recherche_et_classement(
        {"q": requete_texte},   
        fichiers,
        bigrammes=bigrammes,
        donnees=donnees,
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