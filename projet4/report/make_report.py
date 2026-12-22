import json, pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from reportlab.lib.utils import ImageReader

FIG = "outputs/figures/"; MET = "outputs/metrics/"
df = pd.read_csv(MET + "results.csv"); an = json.load(open(MET + "analyse.json")); ex = json.load(open(MET + "exploration.json"))
rob = pd.read_csv(MET + "robustesse.csv"); cmp_ = json.load(open(MET + "classical_compare.json"))
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=5, alignment=4)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#1f3a5f"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1f3a5f"))
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.2, leading=10.5, alignment=1, textColor=colors.HexColor("#333333"))
TC = ParagraphStyle("TC", parent=B, fontSize=7.8, leading=9.6, alignment=0, spaceAfter=0)
S = []; nfig = [0]; ntab = [0]
def P(t, st=B): S.append(Paragraph(t, st))
def fig(name, cap, w=15.5):
    nfig[0] += 1; ir = ImageReader(FIG + name); iw, ih = ir.getSize()
    S.append(KeepTogether([Image(FIG + name, width=w * cm, height=w * cm * ih / iw), Paragraph(f"<b>Figure {nfig[0]}.</b> {cap}", CAP), Spacer(1, 6)]))
def table(rows, widths, cap, header=True):
    ntab[0] += 1
    rows = [[Paragraph(str(c), TC) for c in r] for r in rows]
    t = Table(rows, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), .4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header: st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f5")))
    t.setStyle(TableStyle(st))
    S.append(KeepTogether([Paragraph(f"<b>Tableau {ntab[0]}.</b> {cap}", CAP), Spacer(1, 2), t, Spacer(1, 8)]))
pc = lambda x: f"{100 * x:.1f}".replace(".", ",")
g = lambda run: df[df.run == run].iloc[0]

# ---- titre
S.append(Spacer(1, 3 * cm))
P("<font size=20><b>Classification d'images : descripteurs classiques contre réseau convolutionnel</b></font>", ParagraphStyle("t", parent=B, alignment=1, leading=26))
P("<font size=12>Projet 4 — Module Vision par Ordinateur</font>", ParagraphStyle("t2", parent=B, alignment=1, spaceBefore=10))
P("Enseignant : Mohammed El Hassouni<br/>Étudiant : El Hadji Mbaye Bassine Ndiaye (JM4) — Junia, Rabat<br/>Décembre 2026", ParagraphStyle("t3", parent=B, alignment=1, spaceBefore=14))
S.append(Spacer(1, 1 * cm))
P("<b>Résumé.</b> Nous comparons, sur Fashion-MNIST, un pipeline fondé sur des descripteurs conçus à la main (HOG + LBP, puis SVM à noyau RBF) à un petit CNN entraîné depuis zéro (60 986 paramètres). Les deux méthodes utilisent exactement les mêmes découpages et sous-ensembles (10, 25, 50, 100 % des données d'apprentissage). Avec toutes les données, le CNN atteint une macro-F1 de test de "
  f"{pc(g('cnn_f100_noaug').test_macro_f1)} % contre {pc(g('classical_f100').test_macro_f1)} % pour le pipeline classique, avec une latence environ 20 fois plus faible et un modèle environ 100 fois plus léger. L'avantage du CNN est net dès 25 % des données. Sur des perturbations (bruit, flou, rotation), le SVM s'effondre bien plus que le CNN ; en revanche une baisse de contraste pénalise davantage le CNN. Contre toute attente, l'augmentation de données dégrade les résultats dans notre budget de 10 époques.")
S.append(PageBreak())

# ---- 1 intro
P("1. Introduction et problématique", H1)
P("Avant l'apprentissage profond, la classification d'images reposait sur des <b>descripteurs conçus à la main</b> (HOG pour les structures et orientations, LBP pour les textures) suivis d'un classifieur classique. Un <b>CNN</b> apprend au contraire ses propres filtres. Le sujet demande de comparer les deux approches avec un protocole équitable, en insistant sur trois points : le faible volume de données, l'interprétabilité et le coût de calcul.")
P("<b>Question principale :</b> à partir de quelle quantité de données un CNN entraîné depuis zéro dépasse-t-il le pipeline HOG/LBP + classifieur, et à quel coût ? <b>Hypothèses :</b> (H1) avec peu de données le pipeline classique est compétitif ; (H2) l'augmentation de données aide le CNN ; (H3) les descripteurs classiques sont plus fragiles aux perturbations d'image. <b>Difficultés :</b> classes visuellement proches (Chemise, T-shirt, Pull, Manteau), budget de calcul limité (CPU, un seul cœur), risque de fuite d'information entre apprentissage et test.")

# ---- 2 données
P("2. Données", H1)
P(f"<b>Jeu retenu : Fashion-MNIST</b> (Zalando Research, licence MIT, téléchargé depuis le dépôt GitHub officiel). Il s'agit de 70 000 images 28×28 en niveaux de gris de 10 classes d'articles : T-shirt/top, Pantalon, Pull, Robe, Manteau, Sandale, Chemise, Basket, Sac, Bottine. Choix justifié par le sujet (version introductive) et par le temps de calcul disponible (CPU) : les expériences à plusieurs fractions de données restent faisables. Les classes sont <b>parfaitement équilibrées</b> (1 000 images par classe en test). Le jeu est simple, mais la difficulté visuelle existe : silhouettes très proches pour les hauts, résolution de seulement 28×28 pixels.")
P(f"<b>Découpage :</b> {ex['n_train']} images d'apprentissage et {ex['n_val']} de validation (tirées de façon stratifiée dans les 60 000 images d'apprentissage officielles, graine 42), et {ex['n_test']} images de test officielles. Contrôles : recouvrement train/val = {ex['overlap_train_val']}, images identiques entre train et test = {ex['images_identiques_train_test']}. Le découpage est sauvegardé (<font face='Courier'>outputs/metrics/split.json</font>). <b>Sous-ensembles faibles données :</b> 10, 25, 50, 100 % (5 000, 12 500, 25 000, 50 000 images), stratifiés et <b>emboîtés</b> (le 10 % est inclus dans le 25 %, etc.) ; les mêmes images sont utilisées par toutes les méthodes. <b>Prétraitements :</b> pixels divisés par 255 pour le CNN (moyenne {ex['pixel_mean']:.2f}, écart-type {ex['pixel_std']:.2f}) ; images brutes (uint8) pour les descripteurs. <b>Augmentation (CNN uniquement) :</b> miroir horizontal et translation de ±2 pixels, tirés à la volée.")
fig("exemples_classes.png", "Trois exemples par classe (jeu d'apprentissage).", 15.5)
fig("hog_lbp.png", "Visualisation des descripteurs sur une chemise : orientations HOG et code LBP.", 11)

# ---- 3 classique
P("3. Méthode classique", H1)
P("<b>Descripteurs (deux familles) :</b> <b>HOG</b> (9 orientations, cellules 7×7 pixels, blocs 2×2 cellules : 324 valeurs) capture les contours et formes ; <b>LBP</b> uniforme (8 voisins, rayon 1, histogramme normalisé sur une grille 2×2 : 40 valeurs) capture les micro-textures. Vecteur final : <b>364 dimensions</b>. Les histogrammes de couleurs n'ont pas de sens sur des images en niveaux de gris, ORB/SIFT sont peu pertinents à 28×28.")
P("<b>Normalisation :</b> standardisation (moyenne 0, écart-type 1) dont les paramètres sont appris <u>uniquement</u> sur le sous-ensemble d'apprentissage utilisé, jamais sur le test. <b>Choix du classifieur sur la validation</b> (25 % des données, tableau 1) : le SVM à noyau RBF est nettement le meilleur et est retenu. Pour chaque fraction, le paramètre C est choisi parmi {1, 10} sur la macro-F1 de validation (gamma = « scale »). Une PCA à 100 composantes a aussi été testée et abandonnée (environ 1,2 point de précision en moins sur la validation).")
rows = [["Classifieur", "Précision (validation)", "Macro-F1 (validation)", "Temps d'apprentissage (s)"]] + [[c["classifieur"], pc(c["accuracy"]), pc(c["macro_f1"]), c["fit_s"]] for c in cmp_]
table(rows, [5, 3.7, 3.7, 4], "Comparaison de classifieurs classiques sur descripteurs HOG+LBP, 25 % des données, <b>calculée sur la validation</b> (%). La régression logistique n'a pas totalement convergé en 300 itérations.")
P("<b>Probabilités :</b> pour afficher une confiance dans la démonstration, une régression logistique est ajustée sur les scores du SVM avec le jeu de validation (calibration simple).")

# ---- 4 DL
P("4. Méthode deep learning", H1)
P("<b>Architecture (SmallCNN)</b> : 3 blocs [Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2] avec 16, 32 puis 64 filtres, suivis d'un classifieur [Flatten → Dropout 0,3 → Linear(576, 64) → ReLU → Dropout 0,3 → Linear(64, 10)]. <b>60 986 paramètres</b>, 0,25 Mo sur disque. <b>Perte :</b> entropie croisée. <b>Optimisation :</b> Adam (taux 0,001, décroissance des poids 0,0001), planification en cosinus, lots de 128, 10 époques, graine 42. <b>Régularisation :</b> dropout, BatchNorm, et (pour une variante) augmentation. <b>Sélection :</b> à chaque époque on calcule la macro-F1 de validation et on conserve les poids de la meilleure époque ; le test est évalué <u>une seule fois</u> avec ce modèle.")
P("<b>Transfert d'apprentissage (facultatif) :</b> non réalisé. L'environnement de calcul utilisé pour ce travail ne permettait pas de télécharger les poids préentraînés (ResNet-18, MobileNetV3) ; nous ne présentons donc aucun résultat à ce sujet (voir pistes d'amélioration).")

# ---- 5 protocole
P("5. Protocole expérimental", H1)
P("<b>Métriques :</b> précision (accuracy) et <b>macro-F1</b> = moyenne des F1 des 10 classes, F1<sub>c</sub> = 2·précision<sub>c</sub>·rappel<sub>c</sub> / (précision<sub>c</sub> + rappel<sub>c</sub>). Comme les classes sont équilibrées, les deux sont proches. <b>Coûts :</b> nombre de paramètres (CNN) ou de vecteurs de support (SVM), taille sur disque, temps d'entraînement, latence CPU par image (moyenne sur 200 images, image par image, 1 cœur ; pour le pipeline classique elle inclut l'extraction des descripteurs). <b>Ressources :</b> un cœur CPU, 3 Go de RAM. <b>Graines :</b> 42 partout (découpage, sous-ensembles, initialisation, augmentation). <b>Critères de sélection :</b> macro-F1 de validation. Le CNN « principal » est celui qui a la meilleure macro-F1 de validation parmi les deux CNN entraînés sur 100 % des données (ici : sans augmentation). <b>Limite méthodologique :</b> une seule graine par configuration, donc pas d'écart-type ; avec 10 000 images de test, l'incertitude d'une précision est d'environ ±0,3 point, et des écarts plus petits que cela ne doivent pas être interprétés.")

# ---- 6 résultats
P("6. Résultats", H1)
rows = [["Méthode", "% des données", "Images", "Macro-F1 validation", "Précision test", "Macro-F1 test"]]
for lab, pat in [("HOG+LBP+SVM", "classical_f{}"), ("CNN sans augmentation", "cnn_f{}_noaug"), ("CNN avec augmentation", "cnn_f{}_aug")]:
    for f in [10, 25, 50, 100]:
        r = g(pat.format(f)); rows.append([lab, f, int(f * 500), pc(r.val_macro_f1), pc(r.test_accuracy), pc(r.test_macro_f1)])
table(rows, [4.4, 2.2, 1.8, 3, 2.6, 2.6], "Comparaison principale (%). Validation : sélection ; <b>test : évalué une seule fois par modèle</b>. Mêmes images pour toutes les méthodes à une fraction donnée.")
fig("courbe_donnees.png", "Macro-F1 de test en fonction de la quantité de données d'apprentissage (axe horizontal logarithmique).", 10.5)
c, n = g("classical_f100"), g("cnn_f100_noaug")
rows = [["Méthode (100 % des données)", "Paramètres / vecteurs de support", "Taille sur disque", "Temps d'apprentissage", "Latence par image (CPU)"],
        ["HOG+LBP+SVM", f"{int(c.params_ou_sv)} vecteurs de support (364 dimensions)", f"{c.size_mb:.1f} Mo".replace(".", ","), f"{c.train_time_s:.0f} s", f"{c.latency_ms:.1f} ms".replace(".", ",")],
        ["CNN (sans augmentation)", f"{int(n.params_ou_sv)} paramètres", f"{n.size_mb:.2f} Mo".replace(".", ","), f"{n.train_time_s:.0f} s", f"{n.latency_ms:.2f} ms".replace(".", ",")]]
table(rows, [4, 4.6, 2.5, 3, 3], "Coûts de calcul (1 cœur CPU partagé ; les valeurs absolues dépendent de la machine, leur rapport est plus informatif). Le temps d'apprentissage du SVM ne compte pas la recherche de C.")
P(f"<b>Lecture.</b> Le CNN est meilleur à toutes les fractions (macro-F1 de test : {pc(g('cnn_f10_noaug').test_macro_f1)} contre {pc(g('classical_f10').test_macro_f1)} à 10 % ; {pc(g('cnn_f100_noaug').test_macro_f1)} contre {pc(g('classical_f100').test_macro_f1)} à 100 %). À 10 % l'écart (0,4 point) est du même ordre que l'incertitude statistique : on ne peut pas conclure à un avantage ; à partir de 25 % l'écart atteint 1,8 point, puis 2,1 points à 50 %, et dépasse l'incertitude d'environ 0,3 à 0,4 point. Il se creuse ensuite jusqu'à environ 2,5 points à 100 %. Le pipeline classique progresse peu avec les données (84,6 → 88,7 %), le CNN davantage (85,0 → 91,2 %). <b>Réponse à la question :</b> dans notre protocole, le CNN dépasse le pipeline classique dès 25 % des données, et le niveau de 10 % est un quasi-ex æquo. L'hypothèse H1 est donc partiellement confirmée.")
P("<b>Augmentation (H2 non confirmée).</b> Avec augmentation, les résultats sont <i>moins bons</i> à toutes les fractions (−1,6 point de macro-F1 à 100 %, −5,9 points à 10 %). Explication plausible, non testée : avec seulement 10 époques, le réseau n'a pas le temps d'apprendre les données augmentées (la perte d'apprentissage reste plus haute, figure 4), l'augmentation agit comme une régularisation excessive pour un si petit réseau. Nous n'avons pas testé davantage d'époques ni d'autres augmentations, donc nous ne concluons pas que l'augmentation est inutile en général, seulement qu'elle ne l'est pas ici dans ce budget. L'analyse par classe de l'effet de l'augmentation n'a pas été faite.")
fig("courbes_apprentissage.png", "Perte d'apprentissage et macro-F1 de validation par époque, CNN entraîné sur 100 % des données.", 12)

# ---- 7 ablations / robustesse
P("7. Ablations et robustesse", H1)
P("<b>Ablations</b> (une modification à la fois, CNN sans augmentation, 25 % des données, même découpage, 10 époques). La référence est le CNN complet à 25 %.")
ab = [("CNN complet (référence)", "cnn_f25_noaug"), ("Sans BatchNorm", "abl_nobn"), ("Sans dropout (0 au lieu de 0,3)", "abl_nodrop"), ("2 blocs au lieu de 3", "abl_depth2")]
rows = [["Variante", "Paramètres", "Macro-F1 validation", "Précision test", "Macro-F1 test"]] + [[l, int(g(r).params_ou_sv), pc(g(r).val_macro_f1), pc(g(r).test_accuracy), pc(g(r).test_macro_f1)] for l, r in ab]
table(rows, [5.6, 2.4, 3.2, 2.6, 2.6], "Ablations à 25 % des données (%). Test évalué une seule fois par modèle.")
P("<b>BatchNorm est la composante la plus importante</b> : sans elle, la macro-F1 de test chute de 5,7 points (82,6 contre 88,3 %), l'entraînement converge beaucoup plus lentement en 10 époques. Le dropout n'apporte rien ici : sans dropout le résultat est même légèrement meilleur (+0,6 point de test, +0,8 de validation), sans doute parce que le réseau est petit et entraîné peu longtemps. Nous avons gardé la configuration fixée avant les ablations plutôt que de la modifier a posteriori ; c'est une piste d'amélioration. Réduire à 2 blocs coûte peu (−0,1 point de test) mais le nombre de paramètres <i>augmente</i> (105 914) car la dernière couche dense voit une carte plus grande (7×7 au lieu de 3×3) ; il n'y a donc pas de gain de coût.")
P("<b>Robustesse.</b> Quatre perturbations sont appliquées aux <b>mêmes</b> 2 000 premières images de test pour les deux modèles principaux (100 % des données), sans réentraînement : bruit gaussien (écart-type 0,15 sur l'échelle [0, 1]), flou gaussien (sigma = 1), rotation de 15 degrés, contraste divisé par deux.")
rows = [["Perturbation", "SVM macro-F1", "CNN macro-F1"]] + [[r.perturbation, pc(r.svm_macro_f1), pc(r.cnn_macro_f1)] for r in rob.itertuples()]
table(rows, [5, 4, 4], "Robustesse, macro-F1 (%) sur 2 000 images de test perturbées (ligne « aucune » : mêmes images non perturbées).")
fig("exemples_perturbations.png", "Exemples de perturbations (première ligne : images non perturbées).", 8)
fig("robustesse.png", "Macro-F1 sous perturbation : le SVM s'effondre sur le bruit et le flou ; le CNN perd moins, sauf sur le contraste.", 11)
P("<b>Lecture.</b> Le bruit détruit les gradients locaux sur lesquels reposent HOG et LBP (macro-F1 du SVM : 30,7 %) ; le flou supprime les textures (45,2 %). Le CNN, plus robuste, perd tout de même environ 20 points. Notre hypothèse H3 est confirmée pour le bruit, le flou et la rotation. <b>Exception :</b> avec un contraste réduit de moitié, le SVM tient mieux (81,5 % contre 71,2 %) : les orientations de gradient normalisées par bloc dans HOG sont peu sensibles à l'amplitude, alors que le CNN n'a jamais vu ce type de variation. Aucune de ces perturbations n'était présente à l'apprentissage ; ces chiffres mesurent une dégradation, pas la qualité absolue.")

# ---- 8 erreurs
P("8. Analyse des erreurs", H1)
fig("matrices_confusion.png", "Matrices de confusion sur le test (100 % des données, 10 000 images).", 16)
fig("f1_par_classe.png", "F1 par classe sur le test.", 12.5)
pr = an["paires_difficiles"]
P(f"<b>Classes bien décrites par HOG/LBP :</b> Sac (F1 98,3 %), Pantalon (97,4 %), Bottine (96,8 %), Sandale (96,6 %) : silhouettes très distinctes. <b>Classes difficiles pour les deux méthodes :</b> Chemise (F1 69,1 % pour le SVM, 73,7 % pour le CNN), puis T-shirt/top, Pull et Manteau (80 à 87 %). Les paires les plus confondues sont Chemise ↔ T-shirt/top ({pr['classical'][0][2]} + {pr['classical'][1][2]} erreurs pour le SVM, {pr['cnn'][0][2]} + {pr['cnn'][1][2]} pour le CNN), Chemise → Manteau et Pull ↔ Manteau. Le CNN améliore toutes les classes, surtout Pull (+6,0), Manteau (+5,4) et T-shirt (+2,8), mais ne règle pas la confusion Chemise/T-shirt, qui tient à des silhouettes quasi identiques à 28×28 pixels.".replace("↔", "&lt;-&gt;").replace("→", "-&gt;"))
fig("filtres_couche1.png", "Filtres 3×3 appris par la première couche du CNN.", 12.5)
P("<b>Filtres de la première couche.</b> Plusieurs filtres montrent des bandes positives/négatives orientées, qui ressemblent à des détecteurs de contours, mais beaucoup sont moins lisibles (motifs mixtes) : avec BatchNorm et seulement 16 filtres 3×3, la lecture visuelle est limitée. Ils ressemblent donc <i>en partie</i> à des opérateurs orientés, ce qui est cohérent avec l'idée que le CNN réapprend des détecteurs proches de HOG, mais nous ne l'avons pas mesuré quantitativement.")
fig("gradcam_reussites.png", "Grad-CAM (dernière couche convolutive) sur des prédictions correctes.", 11)
P("<b>Grad-CAM.</b> Sur les hauts (T-shirt, Pull), l'activation se concentre sur le col et le haut du buste, zone discriminante. Pour les chaussures, elle est plus diffuse et touche aussi des zones de fond et les bords de l'image. Les cartes sont à faible résolution (7×7 agrandies) et les bords peuvent produire des artefacts de remplissage : <b>elles ne prouvent pas</b> que le réseau regarde « le bon objet », elles montrent qu'il s'appuie surtout sur la silhouette de l'objet, parfois accompagnée de zones de fond. Les cartes Grad-CAM n'ont été produites que pour le CNN.")
fig("gradcam_echecs.png", "Les 8 erreurs du CNN avec la plus forte confiance (test, 100 % des données), avec la prédiction du SVM.", 16)
com = {3084: "Un long manteau ceinturé, à silhouette étroite, ressemble à une robe ; les deux modèles se trompent de la même façon.",
       2914: "Chaussure montante (type basket montante) : proche d'une bottine ; les deux modèles prédisent Bottine.",
       23: "Bottine à brides ouvertes : les ouvertures la font ressembler à une sandale ; les deux modèles se trompent.",
       787: "L'image montre une pièce longue et étroite plus proche d'une robe que d'un pantalon : étiquette probablement ambiguë ou bruitée.",
       4782: "Basket basse, claire : le CNN prédit Sandale, le SVM est correct. Le Grad-CAM se concentre sur la semelle et le bas de l'image.",
       3880: "Pull à rayures sombres très marquées qui découpent la silhouette : les deux modèles se trompent, de manières différentes (Pantalon pour le CNN, Robe pour le SVM).",
       3531: "Vêtement long sans manches : proche d'une robe, étiquette T-shirt/top probablement ambiguë ; les deux modèles prédisent Robe.",
       5077: "Chaussure massive à texture marquée : confusion Bottine/Basket ; les deux modèles prédisent Basket."}
rows = [["Indice test", "Classe réelle", "CNN (confiance)", "SVM", "Commentaire (interprétation visuelle, non vérifiée)"]]
for e in an["echecs"]:
    rows.append([e["idx"], e["reel"], f"{e['cnn']} ({e['confiance_cnn']:.2f})".replace(".", ","), e["svm"], com[e["idx"]]])
table(rows, [1.6, 2.2, 3.1, 2.0, 8.2], "Cas d'échec commentés. Les commentaires sont des lectures visuelles ; l'ambiguïté d'étiquette est une hypothèse, pas une certitude.")
P("Dans ces cas, <b>les deux modèles font la même erreur 6 fois sur 8</b> : une part des erreurs restantes vient de l'ambiguïté des images (et peut-être d'étiquettes discutables), pas du choix de méthode. Le CNN est très confiant (confiance supérieure à 0,99) même quand il se trompe : la confiance n'est pas une bonne mesure de fiabilité ici, ce qui motiverait une calibration ou un seuil prudent dans la démonstration (le seuil d'avertissement est fixé à 60 %, sans validation spécifique).")

# ---- 9 conclusion
P("9. Conclusion et limites", H1)
P(f"<b>Réponse à la question initiale.</b> Un CNN compact entraîné depuis zéro dépasse le pipeline HOG+LBP+SVM dès 25 % des données (+1,8 point de macro-F1, puis +2,1 à 50 % et +2,5 à 100 %), atteint {pc(g('cnn_f100_noaug').test_macro_f1)} % à 100 % contre {pc(g('classical_f100').test_macro_f1)} %, avec un modèle beaucoup plus léger (0,25 Mo contre 29,6 Mo) et plus rapide à l'inférence (environ 0,4 ms contre 8 ms par image sur CPU), mais un entraînement plus long (environ 200 s contre 86 s). Le CNN est aussi plus robuste au bruit, au flou et à la rotation. Le modèle « le plus précis » est ici aussi le plus adapté à un déploiement léger. Le pipeline classique reste intéressant si l'on ne dispose d'aucune capacité d'entraînement profond, avec peu de données (écart non significatif à 10 %), ou face à une baisse de contraste.")
P("<b>Limites</b> (à ne pas minimiser) : une seule graine par configuration, donc pas d'intervalle de confiance entre exécutions ; 10 époques seulement, ce qui défavorise l'augmentation et le dropout ; un jeu de données simple et propre (Fashion-MNIST) qui limite la portée des conclusions ; une grille de recherche réduite (C ∈ {1, 10}) ; une robustesse mesurée sur 2 000 images ; aucun transfert d'apprentissage ; temps de calcul mesurés sur un cœur CPU partagé ; Grad-CAM uniquement pour le CNN.")
P("<b>Pistes d'amélioration réalistes :</b> plusieurs graines avec écart-type ; plus d'époques et augmentation plus douce ; réglage du dropout sur la validation ; fine-tuning d'un ResNet-18 ou MobileNetV3 préentraîné (sur images redimensionnées) ; calibration des probabilités du CNN ; détection d'images hors distribution (photos réelles) ; jeu plus difficile (CIFAR-10, EuroSAT, NEU).")
P("<b>Reproductibilité.</b> Dépôt, commandes et versions : voir <font face='Courier'>README.md</font>. Résultats exportés : <font face='Courier'>outputs/metrics/results.csv</font>, <font face='Courier'>robustesse.csv</font>, <font face='Courier'>analyse.json</font>. Démonstration : <font face='Courier'>streamlit run app/app.py</font>, sans réentraînement.")

def foot(c, d):
    c.setFont("Helvetica", 8); c.drawCentredString(A4[0] / 2, 1.2 * cm, f"Projet 4 — Vision par Ordinateur — page {d.page}")
SimpleDocTemplate("report/rapport.pdf", pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                  title="Projet 4 — Classification : descripteurs classiques contre CNN", author="El Hadji Mbaye Bassine Ndiaye").build(S, onFirstPage=foot, onLaterPages=foot)
print("ok")
