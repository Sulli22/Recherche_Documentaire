import re
import string
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer
from lexique import vocabulaire_corpus
from positional_index import positional_index
from read_queries import charger_donnees_position, charger_stopWord
from tolerance import corriger_mot
 
OPERATEURS = {"and", "or", "not"}
 
 
def preparer_requete_tfidf(requete_texte, stop_words):
    stemmer = PorterStemmer()
    fdist = FreqDist()
    for mot in requete_texte.split():
        m_low = mot.lower().strip(string.punctuation)
        if not m_low or m_low in {"and", "or", "not"} or "\\" in m_low or "*" in m_low:
            continue
        m_stem = stemmer.stem(m_low)
        if stop_words and (m_low in stop_words or m_stem in stop_words):
            continue
        fdist[m_stem] += 1
    return fdist
 
 
def corriger_texte_requete(contenu, stop_words=None, vocab=None):
    contenu = contenu.replace('"', ' " ')
    stemmer = PorterStemmer()
    mots_corriges = []
    corrections = {}
 
    for mot in contenu.split():
        nu = mot.strip(string.punctuation)
        nu_low = nu.lower()
 
        if (
            mot.lower() in OPERATEURS
            or any(c in mot for c in '"*\\')
            or len(nu_low) <= 2
            or not nu_low.isalpha()
        ):
            mots_corriges.append(mot)
            continue
 
        if stop_words and nu_low in stop_words:
            mots_corriges.append(mot)
            continue
 
        mot_stem = stemmer.stem(nu_low)
        if vocab and (nu_low in vocab or mot_stem in vocab):
            mots_corriges.append(mot)
            continue
 
        corrige = corriger_mot(nu_low)
        if corrige != nu_low:
            corrections[nu] = corrige
            mot = mot.replace(nu, corrige)
 
        mots_corriges.append(mot)
 
    return " ".join(mots_corriges), corrections
 
 
def proximite_position(a, b, ecart, nom_doc, donnees=None):
    stemmer = PorterStemmer()
    if donnees is None:
        donnees, _ = charger_donnees_position(nom_doc)
    mots = [stemmer.stem(a.lower()), stemmer.stem(b.lower())]
 
    index_mots = [positional_index(mot, donnees)["docs"] for mot in mots]
 
    docs_communs = list(index_mots[0].keys())
    for postings in index_mots[1:]:
        docs_communs = [doc for doc in docs_communs if doc in postings]
 
    resultats = []
    for docno in docs_communs:
        positions_premier_mot = index_mots[0][docno]
        positions_deuxieme_mot = index_mots[1][docno]
        for pos_debut in positions_premier_mot:
            tr = False
            for i in range(0, ecart + 1):
                if (pos_debut + i) in positions_deuxieme_mot or (pos_debut - i) in positions_deuxieme_mot:
                    tr = True
                    break
            if tr:
                resultats.append(docno)
                break
 
    return resultats
 
 
def phrase_position(phrase, nom_doc, donnees=None):
    if not phrase:
        return []
 
    if donnees is None:
        donnees, _ = charger_donnees_position(nom_doc)
 
    stemmer = PorterStemmer()
    mots = [stemmer.stem(j.lower()) for j in phrase]
 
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
 
 
def recherche_mots_simples(mots_liste, nom_doc, donnees=None, stop_words=None):
    if not mots_liste:
        return []
 
    if donnees is None:
        donnees, _ = charger_donnees_position(nom_doc)
 
    stemmer = PorterStemmer()
    mots_utiles = []
    for mot in mots_liste:
        m_low = mot.lower().strip(string.punctuation)
        if not m_low:
            continue
        if stop_words and (m_low in stop_words or stemmer.stem(m_low) in stop_words):
            continue
        mots_utiles.append(m_low)
 
    if not mots_utiles:
        mots_utiles = [m.lower().strip(string.punctuation) for m in mots_liste if m.strip(string.punctuation)]
    if not mots_utiles:
        return []
 
    ensembles_docs = []
    for mot in mots_utiles:
        mot_stem = stemmer.stem(mot)
        docs_mot = set(positional_index(mot_stem, donnees)["docs"].keys())
        ensembles_docs.append(docs_mot)
 
    return list(set.union(*ensembles_docs))
 
 
def decouper_par_mot(mots, positions_sep):
    morceaux = []
    aux = 0
    fin = len(mots)
 
    if positions_sep:
        for i in positions_sep:
            if aux < i:
                morceaux.append(mots[aux:i])
            aux = i + 1
 
        if aux < fin:
            morceaux.append(mots[aux:fin])
    else:
        morceaux.append(mots)
 
    return morceaux
 
 
def evaluer_blocs(blocs_or):
    docs_union = set()
 
    for bloc in blocs_or:
        if not bloc:
            continue
 
        if isinstance(bloc[0], list):
            ensembles_and = [set(sous_liste) for sous_liste in bloc if sous_liste]
            if len(ensembles_and) == len(bloc):
                docs_bloc = set.intersection(*ensembles_and)
            else:
                docs_bloc = set()
        else:
            docs_bloc = set(bloc)
 
        docs_union |= docs_bloc
 
    return list(docs_union)
 
 
def evaluer_morceau(morceau, morceaux_guillemets, positions, nom_doc, donnees, stop_words):
    if not morceau:
        return []
 
    est_negation = morceau[0].lower() == "not"
    cible = morceau[1:] if est_negation else morceau
    if not cible:
        return []
 
    # MODIFIÉ : une phrase est maintenant représentée par UN jeton "__phraseN__"
    if len(cible) == 1 and cible[0] in morceaux_guillemets:
        docs = set(traitement_guillemet(morceaux_guillemets[cible[0]], positions, nom_doc, donnees))
    else:
        docs = set(traitement_requete(cible, positions, nom_doc, donnees, stop_words))
 
    if est_negation and donnees is not None:
        tous_les_docs = set(donnees.keys())
        return list(tous_les_docs - docs)
 
    return list(docs)
 
 
def traitement_requete(requete, positions, nom_doc=None, donnees=None, stop_words=None):
    for idx, el in enumerate(requete):
        match = re.search(r"\\(\d+)", el)
        if match and idx > 0 and idx + 1 < len(requete):
            a = requete[idx - 1]
            b = requete[idx + 1]
            ecart = int(match.group(1))
            return proximite_position(a, b, ecart, nom_doc, donnees)
 
    return recherche_mots_simples(requete, nom_doc, donnees, stop_words)
 
 
def traitement_guillemet(requete, positions, nom_doc=None, donnees=None):
    return phrase_position(requete, nom_doc, donnees)
 
 
def lecture_requete(requetes, nom_doc=None):
    doc_rep = {}
    donnees_globales, _ = charger_donnees_position(nom_doc) if nom_doc is not None else (None, None)
    vocab = vocabulaire_corpus(donnees_globales)
    stop_words = charger_stopWord("data/stopwords.txt")
 
    for id_requete, contenu in requetes.items():
        contenu, _ = corriger_texte_requete(contenu, stop_words, vocab=vocab)
 
        # MODIFIÉ : chaque phrase "..." est remplacée par UN jeton avant la découpe.
        # Les and/or/not situés à l'intérieur d'une phrase ne peuvent donc plus être
        # pris pour des opérateurs. La phrase est mémorisée dans morceaux_guillemets.
        morceaux_guillemets = {}
        for n, phrase in enumerate(re.findall(r'"([^"]*)"', contenu)):
            morceaux_guillemets[f"__phrase{n}__"] = phrase.split()
            contenu = contenu.replace(f'"{phrase}"', f" __phrase{n}__ ", 1)
        contenu = contenu.replace('"', " ")  # guillemet orphelin
 
        mots = contenu.split()
        positions = {
            "or": [],
            "and": [],
            "not": [],
            "*": [],
            "backslash_chiffre": [],
        }
 
        for index, element in enumerate(mots):
            elem_min = element.lower()
 
            if elem_min in ("or", "and", "not"):
                positions[elem_min].append(index)
            if "*" in element and re.search(r"[A-Za-z0-9]", element):
                positions["*"].append(index)
            if re.search(r"\\\d", element):
                positions["backslash_chiffre"].append(index)
 
        # SUPPRIMÉ : l'ancien bloc "if pos_guillemets: ..." (devenu inutile,
        # il n'y a plus aucun guillemet dans `mots`).
 
        list_mot_etoile_avec_position = []
        for index, element in enumerate(mots):
            if "*" in element and re.search(r"[A-Za-z0-9]", element):
                morceaux_etoile = re.findall(r"[A-Za-z0-9_-]*\*[A-Za-z0-9*_-]*", element.lower())
                for morceau in morceaux_etoile:
                    morceau_propre = re.sub(r"^(?:and|or|not)|(?:and|or|not)$", "", morceau)
                    if "*" in morceau_propre and re.search(r"[a-z0-9]", morceau_propre):
                        list_mot_etoile_avec_position.append((morceau_propre, index))
 
        resultat_requete = []
        for morceau_or in decouper_par_mot(mots, positions["or"]):
            pos_and_morceau = [idx for idx, el in enumerate(morceau_or) if el.lower() == "and"]
 
            if pos_and_morceau:
                sous_blocs_and = [
                    evaluer_morceau(
                        morceau_and,
                        morceaux_guillemets,
                        positions,
                        nom_doc,
                        donnees_globales,
                        stop_words,
                    )
                    for morceau_and in decouper_par_mot(morceau_or, pos_and_morceau)
                ]
                resultat_requete.append(sous_blocs_and)
            else:
                resultat_requete.append(
                    evaluer_morceau(
                        morceau_or,
                        morceaux_guillemets,
                        positions,
                        nom_doc,
                        donnees_globales,
                        stop_words,
                    )
                )
 
        doc_rep[id_requete] = evaluer_blocs(resultat_requete)
 
    return doc_rep
 