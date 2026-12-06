
import os
from read_queries import charger_donnees, charger_donnees_position, charger_stopWord
from requete import lecture_requete
from outils_requete import top_3_textes


def trouver_fichier_ap():
    for chemin in ("data/AP/AP891216", "data/AP/AP891216/AP891216"):
        if os.path.isfile(chemin):
            return [chemin]
    raise FileNotFoundError("Fichier AP891216 introuvable dans data/AP/")


def main():
    fichiers = trouver_fichier_ap()
    donnees, mots_kgram = charger_donnees(fichiers)
    donnees_pos = charger_donnees_position(fichiers)
    stop_words = charger_stopWord("data/stopwords.txt")

    requetes_test = {
        "not_simple": "goverment AND NOT officals",
        "joker_prefixe": "gover*",
        "joker_et_not": "gover* AND NOT officals",
        "guillemets_et_not": '"united states" AND NOT president',
        "phrase":         '"united states"',
        "phrase_inverse": '"states united"',
        "ou_simple":      "united OR states",
    }

    docs_par_req, req_exp = lecture_requete(
        requetes_test,
        mots_kgram,
        nom_doc=fichiers,
        donnees_globales=donnees_pos,
        stop_words=stop_words,
    )

    for req_id, req_texte in requetes_test.items():
        docs = docs_par_req.get(req_id, [])
        print(f"\n--- [{req_id}] {req_texte} ---")
        print("Requête expansée :", req_exp.get(req_id))
        print("Nb docs filtrés  :", len(docs), "| Premiers :", docs[:5])

    top3 = top_3_textes(
        "gover* AND NOT officals",
        fichiers,
        donnees=donnees,
        bigrammes=mots_kgram,
        stop_words=stop_words,
        donnees_position=donnees_pos,
    )
    print("\n--- Top 3 pour 'gover* AND NOT officals' ---")
    for item in top3:
        extrait = " ".join(item["texte"][:120].split())
        print(f"{item['docno']} ({item['score']:.4f}) : {extrait}...")


if __name__ == "__main__":
    main()

