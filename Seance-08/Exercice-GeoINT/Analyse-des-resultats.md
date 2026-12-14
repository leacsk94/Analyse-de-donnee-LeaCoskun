# Séance 8 – Analyses multivariées : méthodes descriptives
## Analyse des résultats – GEOINT

Ce document accompagne le [script Python](src/main.py) et les tableaux et graphiques produits par celui-ci.

## 1. Analyse en composantes principales (ACP)

### Questions 1a à 1e – Données et inertie

Le tableau SIPRI comprend 173 entités statistiques et 77 variables annuelles, de 1949 à 2025. Les colonnes d'identification sont exclues de l'analyse. Le script remplace les valeurs manquantes par zéro puis centre et réduit les variables annuelles afin de leur donner un poids comparable.

| Facteur | Valeur propre | Variance expliquée | Variance cumulée |
|---|---:|---:|---:|
| F1 | 76,024 | 98,16 % | 98,16 % |
| F2 | 0,947 | 1,22 % | 99,38 % |
| F3 | 0,262 | 0,34 % | 99,72 % |

Le premier axe concentre presque toute l'information. Les deux premiers axes restituent 99,38 % de la variance totale : le plan F1-F2 constitue donc une synthèse particulièrement efficace de ce jeu de données. Cette forte concentration ne signifie cependant pas que tous les pays possèdent des trajectoires identiques.

[Tableau des valeurs propres et variances](src/resultats/question_1e_variances_valeurs_propres.csv)

### Questions 1f à 1h – Individus, contributions et qualité de représentation

![Projection des individus](src/img/question_1g_mapping_individus.png)

Les États-Unis se distinguent très nettement sur F1 (coordonnée 112,38), auquel ils contribuent à hauteur de 96,58 %. Le premier axe traduit principalement l'importance générale des dépenses militaires sur la période, avec une domination statistique américaine particulièrement marquée.

Sur F2, la Chine présente une coordonnée de 10,84 et contribue à 72,21 % de l'inertie de cet axe. La Russie (8,93 %), l'Arabie saoudite (5,05 %) et l'Inde (4,71 %) contribuent également à sa construction. Le second axe permet ainsi de distinguer des profils temporels que le premier axe résume moins bien.

La contribution mesure le poids d'un individu dans la construction d'un axe ; le cosinus carré mesure sa qualité de représentation. Une contribution élevée ne doit donc pas être confondue avec un cosinus carré élevé.

- [Coordonnées des individus](src/resultats/question_1f_coordonnees_individus.csv)
- [Contributions](src/resultats/question_1h_contributions_individus.csv)
- [Cosinus carrés](src/resultats/question_1h_cosinus_carres_individus.csv)

### Question 1i – Cercle des corrélations

![Cercle des corrélations](src/img/question_1i_cercle_correlations.png)

Les années présentent des coordonnées très fortement positives sur F1. Les années les plus récentes se distinguent davantage sur F2 (2025 : 0,308 ; 2024 : 0,262). Cette configuration est compatible avec une différenciation des trajectoires récentes de dépenses militaires, mais ne suffit pas à démontrer une causalité géopolitique.

Une réserve technique concerne le calcul des coordonnées des variables : le centrage-réduction de StandardScaler repose sur une variance de population, tandis que PCA utilise une variance d'échantillon. Quelques coordonnées dépassent ainsi légèrement 1 ; une correction multiplicative par la racine de (n-1)/n permettrait d'obtenir des corrélations strictement normalisées.

[Coordonnées des variables](src/resultats/question_1i_coordonnees_variables.csv)

### Limites

L'imputation des données manquantes par zéro peut confondre absence d'information et absence de dépenses. Il faut également tenir compte des changements d'entités politiques au cours de la période. La domination américaine sur F1 limite la capacité du plan à différencier les pays de moindre poids ; une analyse complémentaire sur données transformées ou sans cet individu dominant serait utile.

## 2. Analyse des correspondances multiples (ACM)

### Questions 2a à 2e – Construction et valeurs propres

L'ACM porte sur huit variables qualitatives décrivant les races de chiens : taille, poids, vitesse, intelligence, affection, agressivité, fonction et origine. Le tableau disjonctif complet représente chaque modalité par une variable binaire. L'ACM est calculée sur huit facteurs.

Les deux premières valeurs propres sont respectivement de 0,494 et 0,377, contre 0,270 pour F3. Les premiers axes sont donc les plus structurants parmi les axes calculés, sans que cela implique une restitution aussi complète qu'en ACP.

- [Tableau disjonctif complet](src/resultats/question_2c_tableau_disjonctif_complet.csv)
- [Valeurs propres](src/resultats/question_2e_valeurs_propres.csv)

### Questions 2f à 2h – Interprétation des projections

![Projection des races](src/img/question_2g_mapping_races.png)

![Projection des modalités](src/img/question_2g_mapping_modalites.png)

F1 oppose notamment les petites tailles et faibles poids (coordonnées proches de -1,24 et -1,21) aux grandes tailles et poids élevés (+0,81 et +1,05). La fonction de compagnie se situe du côté négatif (-1,15) et la fonction d'utilité du côté positif (+0,98). Le Chihuahua et le Pékinois ont ainsi des coordonnées proches sur le plan, à l'opposé du Dogue allemand.

F2 oppose davantage les modalités de vitesse et de poids : les poids élevés se situent du côté positif (+1,14), tandis que la fonction de chasse se situe du côté négatif (-0,71). Le Saint-Bernard et l'Épagneul breton illustrent cette opposition avec des coordonnées respectives de +0,95 et -1,14 sur F2.

Ces rapprochements décrivent des associations dans le jeu de données, et non des relations causales ou des caractéristiques universelles de chaque race. Les modalités rares, notamment certaines origines, peuvent peser fortement sur les axes. Les cosinus carrés permettent de contrôler la qualité de représentation avant d'interpréter les positions.

- [Coordonnées des races](src/resultats/question_2f_coordonnees_lignes.csv)
- [Coordonnées des modalités](src/resultats/question_2f_coordonnees_colonnes.csv)
- [Cosinus carrés des races](src/resultats/question_2h_cos2_lignes.csv)
- [Cosinus carrés des modalités](src/resultats/question_2h_cos2_colonnes.csv)

## Bonus – Classification ascendante hiérarchique

![Dendrogramme](src/img/bonus_cah_sipri.png)

La classification utilise la méthode de Ward sur les dix premiers axes de l'ACP, qui cumulent 99,98 % de la variance. Elle regroupe progressivement les entités en minimisant l'augmentation de l'inertie intra-classe. Le dendrogramme permet d'examiner les proximités statistiques et de choisir un niveau de découpage selon les distances de fusion.

La classification reste dépendante des choix de préparation des données et de la forte domination des États-Unis. Les classes ne doivent pas être assimilées automatiquement à des alliances militaires ou à des blocs géopolitiques.

## Conclusion

L'ACP synthétise des variables quantitatives, tandis que l'ACM explore les associations entre modalités qualitatives. La CAH complète l'ACP en proposant une lecture des ressemblances entre individus. Dans les trois cas, l'interprétation doit rester liée à la qualité des données, aux contributions et à la qualité de représentation.

*Interprétation rédigée à partir des résultats exportés dans le dépôt ; à relire et valider avant remise.*
