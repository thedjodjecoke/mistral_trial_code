# mistral_trial_code

Exemples de formulations variationnelles et d’intégration numérique.

## Notebook de convergence

Le fichier `notebooks/convergence_solution_biaisee.ipynb` compare la convergence vers une solution exacte et vers une solution biaisée par une erreur d’intégration persistante.

Il contient :

- un problème de Poisson en dimension un avec solution exacte construite à partir de fonctions `sin` ;
- une méthode par éléments finis P1 avec raffinement du maillage ;
- un réseau PyTorch à une couche cachée avec activation `sin` ;
- une approche PINN-like basée sur le résidu fort ;
- une approche DRM-like basée sur la minimisation de l’énergie faible ;
- la comparaison des prédictions PINN et DRM pour une source exacte et une source biaisée ;
- des graphiques et des assertions de vérification.

### Exécution

Ouvre le notebook et exécute les cellules dans l’ordre. Les calculs par éléments finis utilisent uniquement la bibliothèque standard Python. La partie ML nécessite PyTorch. Matplotlib est nécessaire pour les graphiques.

```bash
python -m pip install torch matplotlib
```

### Comparaison PINN/DRM

Les deux approches utilisent le même réseau et les mêmes facteurs de source :

- le PINN minimise le résidu fort $-N_{xx}-f$ ;
- le DRM minimise l’énergie $\int_0^1 (\frac12 N_x^2-fN)\,dx$.

Les fréquences des neurones `sin` sont fixées et seuls les poids de sortie sont entraînés avec L-BFGS. Dans cet exemple convexe, les deux approches convergent vers les mêmes cibles. Le notebook vérifie aussi que les prédictions biaisées restent éloignées de la solution exacte.

### Biais cohérent avec la quadrature

Le notebook conserve les exemples à biais imposé et ajoute un calcul de ε à partir :

- de la règle de Simpson pour les éléments finis ;
- des points de collocation et du poids moyen pour le PINN ;
- des points et des poids trapézoïdaux pour le DRM.

Des modèles supplémentaires utilisent ces biais cohérents. Les ε sont ainsi calculés à partir des points et des poids de quadrature réellement utilisés.

Les derniers graphiques représentent les erreurs absolues en échelle logarithmique pour les modèles cohérents PINN et DRM, plutôt que de superposer toutes les prédictions.
