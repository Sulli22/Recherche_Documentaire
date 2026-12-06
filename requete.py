import re
import string
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer

from positional_index import positional_index
from read_queries import charger_donnees_position, charger_stopWord
from tolerance import corriger_mot

OPERATEURS = {"and", "or"}


def preparer_requete_tfidf(requete_texte, stop_words):
    stemmer = PorterStemmer()
    fdist = FreqDist()
    for mot in requete_texte.split():
        m_low = mot.lower().strip(string.punctuation)
        if not m_low or m_low in {"and", "or"} or "\\" in m_low:
            continue
        m_stem = stemmer.stem(m_low)
        if stop_words and (m_low in stop_words or m_stem in stop_words):
            continue
        fdist[m_stem] += 1
    return fdist


def corriger_texte_requete(contenu, stop_words=None):
    contenu = contenu.replace('"', ' " ')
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

def joker(element, bigrammes_docs):
    if not bigrammes_docs:
        return []
    
   
    # Permet de récupérer uniquement le mot avec l'étoile
    morceaux_etoile = re.findall(r"[A-Za-z0-9_-]*\*[A-Za-z0-9*_-]*", element.lower())
    mots_trouves = []
    for morceau in morceaux_etoile:
        if "*" in morceau and re.search(r"[a-z0-9]", morceau):

            morceau_sans_etoile = morceau.replace("*", " ").strip()
            morceau_split = morceau_sans_etoile.split()
            morceau_aux = morceau_sans_etoile
            bigrammes = []

            def ajout_bigrammes(morceau):
                for i in range(0, len(morceau)-1):
                    bigramme = morceau[i:i+2]
                    if bigramme not in bigrammes:
                        bigrammes.append(bigramme)

            if len(morceau_split) == 1:
                if morceau[0] == "*" and morceau[-1] != "*":
                    morceau_aux = morceau_aux+"$"
                elif morceau[0] != "*" and morceau[-1] == "*":
                    morceau_aux = "$" + morceau_aux

                ajout_bigrammes(morceau_aux)
            else:
                morceau_aux = "$"+morceau_split[0]
                ajout_bigrammes(morceau_aux)
                if morceau[-1] != "*":
                    morceau_aux = morceau_split[-1]+"$"
                else:
                    morceau_aux = morceau_split[-1]
                ajout_bigrammes(morceau_aux)

                    

            for i in range(1, len(morceau_split)-1):
                morceau_aux = morceau_split[i]
                ajout_bigrammes(morceau_aux)
            mots_valide = []
                    
            if len(bigrammes)>=1:
                bigramme = bigrammes[0]
                if bigramme in bigrammes_docs.keys():
                    mots_valide = list(bigrammes_docs[bigrammes[0]])
                    
            for i in range(1, len(bigrammes)):
                if bigrammes[i] in bigrammes_docs.keys():
                    mots_valide = [mot for mot in mots_valide if mot in bigrammes_docs[bigrammes[i]]]
                    if not mots_valide:
                        break
                else:
                    mots_valide = []
                    break
            regex = "^"+".*".join(re.escape(m) for m in morceau.split("*")) + "$" 
            mots_valide = [mot for mot in mots_valide if re.match(regex, mot)]
            for mot in mots_valide:
                if mot not in mots_trouves:
                    mots_trouves.append(mot)
            
    return mots_trouves


def expanser_requete(contenu, bigrammes_docs):
    mots = contenu.split()
    nouveaux_mots = []
    for element in mots:
        if "*" in element and re.search(r"[A-Za-z0-9]", element):
            nouveaux_mots.extend(joker(element, bigrammes_docs))
        else:
            nouveaux_mots.append(element)
    return nouveaux_mots
              

def lecture_requete(requetes,bigrammes_docs,nom_doc=None, donnees_globales=None, stop_words=None):
    if donnees_globales is None:
        donnees_globales = charger_donnees_position(nom_doc) if nom_doc is not None else {}
    if stop_words is None:
        stop_words = charger_stopWord("data/stopwords.txt")
    doc_rep = {}
    requetes_expansees = {}
  

    for id_requete, contenu in requetes.items():
        contenu, _ = corriger_texte_requete(contenu, stop_words)
       
        mots = expanser_requete(contenu, bigrammes_docs)      
        requetes_expansees[id_requete] = " ".join(mots)     

        positions = {
                    "or": [],
                    "and": [],
                    '"': [],
                    "*": [],
                    "backslash_chiffre": [],
                }
        
        for index, element in enumerate(mots):
            elem_min = element.lower()
        
            if elem_min in ("or", "and"):
                positions[elem_min].append(index)
            if '"' in element:
                positions['"'].append(index)
            if "*" in element and re.search(r"[A-Za-z0-9]", element):
                positions["*"].append(index)
            if re.search(r"\\\d", element):
                positions["backslash_chiffre"].append(index)
        
        pos_guillemets = positions['"']
        morceaux_guillemets = []
        
        if pos_guillemets:
            for i in range(0, len(pos_guillemets) - 1, 2):
                debut = pos_guillemets[i]
                fin = pos_guillemets[i + 1]
        
                for cle in ("or", "and", "*", "backslash_chiffre"):
                    positions[cle] = [k for k in positions[cle] if not (debut < k < fin)]
        
                if debut < fin:
                    morceaux_guillemets.append(mots[debut + 1 : fin])
        
            mots = [el for idx, el in enumerate(mots) if idx not in pos_guillemets]
            positions["or"] = [idx for idx, el in enumerate(mots) if el.lower() == "or"]
            positions["and"] = [idx for idx, el in enumerate(mots) if el.lower() == "and"]
            positions["*"] = [
                idx for idx, el in enumerate(mots) if "*" in el and re.search(r"[A-Za-z0-9]", el)
            ]
        def est_un_guillemet(morceau):
            return morceau in morceaux_guillemets

        resultat_requete = []
        for morceau_or in decouper_par_mot(mots, positions["or"]):
            pos_and_morceau = [idx for idx, el in enumerate(morceau_or) if el.lower() == "and"]

            if pos_and_morceau:
                sous_blocs_and = []
                for morceau_and in decouper_par_mot(morceau_or, pos_and_morceau):
                    if est_un_guillemet(morceau_and):
                        sous_blocs_and.append(traitement_guillemet(morceau_and, positions, nom_doc, donnees_globales))
                    else:
                        sous_blocs_and.append(traitement_requete(morceau_and, positions, nom_doc, donnees_globales, stop_words))
                resultat_requete.append(sous_blocs_and)
            else:
                if est_un_guillemet(morceau_or):
                    resultat_requete.append(traitement_guillemet(morceau_or, positions, nom_doc, donnees_globales))
                else:
                    resultat_requete.append(traitement_requete(morceau_or, positions, nom_doc, donnees_globales, stop_words))

        doc_rep[id_requete] = evaluer_blocs(resultat_requete)

    return doc_rep, requetes_expansees

