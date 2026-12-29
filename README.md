# mistral_trial_code

Exemples de formulations variationnelles et d’intégration numérique.

## Notebook de convergence

Le fichier `notebooks/convergence_solution_biaisee.ipynb` compare la convergence vers une solution exacte et vers une solution biaisée par une erreur d’intégration persistante.

Il contient :

- un problème de Poisson en dimension un avec solution exacte `sin(pi x)` ;
- une méthode par éléments finis P1 avec raffinement du maillage ;
- un réseau à une couche cachée et un neurone avec activation `sin` ;
- un réseau à une couche cachée et plusieurs neurones `sin`, avec un biais mode par mode ;
- des graphiques optionnels et des assertions de vérification.

### Exécution

Ouvre le notebook et exécute les cellules dans l’ordre. Les calculs utilisent uniquement la bibliothèque standard Python. Matplotlib est optionnel pour les graphiques.

La dernière cellule de code vérifie notamment que :

- la solution exacte est approchée lorsque le maillage est raffiné ;
- la solution biaisée converge vers sa propre cible `(1 + epsilon) u` ;
- l’erreur de la solution biaisée par rapport à la vraie solution reste non nulle ;
- les poids du réseau convergent vers les valeurs exactes ou biaisées attendues.
