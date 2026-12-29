# produit_conv_nn

Comprendre par l'expérience ce que fait la convolution dans un CNN : on fait
glisser des noyaux 1D, 2D et 3D sur un signal, une image et une vidéo, et on
regarde ce qui sort.

![Un noyau glisse sur un signal : multiplier, additionner, avancer](images/convolution_1d.gif)

- `conv.py` : la convolution écrite à la main avec NumPy, pour n'importe quel nombre de dimensions
- `experiences.ipynb` : les expériences, à exécuter dans l'ordre puis à modifier

## Lancer

```
pip install -r requirements.txt
jupyter notebook experiences.ipynb
```

Toutes les données sont fabriquées dans le notebook, il n'y a rien à télécharger.

## Les maths, une animation à la fois

**Notations** : $x$ est l'entrée (taille $n$), $w$ le noyau (taille $k$), $y$ la sortie.
Les indices commencent à 0, comme en Python.

### 1. Le calcul de base

```math
y_i = \sum_{a=0}^{k-1} w_a \, x_{i+a}
```

Pour chaque position $i$, on multiplie les $k$ cases couvertes par les $k$ poids, puis on additionne.
Dans l'animation du haut, à la position 1 :

```math
y_1 = (-1)\times 1 + 0\times 1 + 1\times 5 = 4
```

C'est le produit scalaire entre le noyau et la fenêtre. À amplitude égale, il est
d'autant plus grand que la fenêtre ressemble au noyau : un noyau est un **détecteur de motif**.

**Convolution ou corrélation ?** La convolution des mathématiques lit le noyau à l'envers :

```math
(x * w)_i = \sum_{a} w_a \, x_{i-a}
```

Les CNN ne retournent pas le noyau : ils calculent une *corrélation croisée*. Comme les poids
sont appris, le réseau apprend directement le noyau dans le bon sens. Dans `conv.py`, l'option
`retourner=True` donne la version des mathématiques.

### 2. La marge (padding)

![Des zéros sont ajoutés de chaque côté de l'entrée](images/marge.gif)

On ajoute $m$ zéros de chaque côté. L'entrée passe de $n$ à $n + 2m$ cases, et le noyau peut se
poser à $n + 2m - k + 1$ positions. Pour garder la taille de l'entrée, il faut donc

```math
n + 2m - k + 1 = n \quad\Longrightarrow\quad m = \frac{k-1}{2}
```

ce qui demande un noyau de taille impaire. Ici $k = 3$, donc $m = 1$.

### 3. Le pas (stride)

![Le noyau avance de deux cases à la fois](images/pas.gif)

Le noyau avance de $p$ cases à chaque fois :

```math
y_i = \sum_{a=0}^{k-1} w_a \, x_{p\,i+a}
```

La sortie est environ $p$ fois plus petite.

### 4. La dilatation

![Le noyau lit une case sur deux](images/dilatation.gif)

Les cases lues sont écartées de $d$ :

```math
y_i = \sum_{a=0}^{k-1} w_a \, x_{i+d\,a}
```

Le noyau couvre $d(k-1)+1$ cases avec toujours $k$ poids. Ici, 5 cases avec 3 poids.

**Tout ensemble**, la taille de la sortie vaut

```math
\left\lfloor \frac{n + 2m - d(k-1) - 1}{p} \right\rfloor + 1
```

C'est la fonction `taille_sortie` de `conv.py`.

### 5. Sur une image

![Un noyau 3×3 détecte le bord entre une zone sombre et une zone claire](images/convolution_2d.gif)

Même calcul avec deux indices, un pour les lignes et un pour les colonnes :

```math
y_{i,j} = \sum_{a=0}^{k-1} \sum_{b=0}^{k-1} w_{a,b} \, x_{i+a,\;j+b}
```

Les poids de ce noyau s'annulent quand on les additionne. Sur une zone unie de valeur $c$, la sortie vaut
donc $c \sum w_{a,b} = 0$ : seul le bord ressort.

### 6. Les canaux

![Un noyau par canal, puis une somme](images/canaux.gif)

Une image couleur a $C = 3$ canaux. Chaque filtre $s$ a un noyau par canal, et on additionne les résultats,
plus un biais $\beta_s$ :

```math
y_{s,i,j} = \beta_s + \sum_{c=0}^{C-1} \sum_{a,b} w_{s,c,a,b} \, x_{c,\;i+a,\;j+b}
```

Le noyau glisse sur $i$ et $j$, mais pas sur $c$ : c'est pour cela qu'on parle de convolution **2D**
alors que l'image a trois axes.

**Pourquoi c'est économe.** Avec $S$ filtres, une couche a $S (C k^2 + 1)$ paramètres, quelle que soit la
taille de l'image. Pour 16 filtres 5×5 sur une image RGB : $16 \times (3 \times 25 + 1) = 1216$. Une couche dense qui
relierait une image 32×32×3 à la même sortie (16×28×28) aurait plus de 38 millions de poids.

### 7. Dans le temps

![Sur une vidéo, seul le carré qui bouge ressort](images/video.gif)

Une vidéo $x_{t,i,j}$ a un axe de temps. Le noyau `[-1, 0, 1]` placé sur cet axe donne

```math
y_{t,i,j} = x_{t+2,\,i,\,j} - x_{t,\,i,\,j}
```

Ce qui ne bouge pas s'annule. En rouge, les pixels où le carré vient d'arriver ; en bleu, ceux qu'il vient de quitter.

C'est lié à la dérivée. Pour une fonction $f$ mesurée tous les $h$, la formule de Taylor donne

```math
\frac{f(t+h) - f(t-h)}{2h} = f'(t) + \frac{h^2}{6} f'''(t) + \dots
```

Le noyau calcule le numérateur : à un facteur $2h$ près, c'est une approximation de la dérivée.

### 8. D'où viennent les poids ?

![Un noyau tiré au hasard devient le noyau de Sobel](images/apprentissage.gif)

Ils sont appris. On part de poids au hasard, et on mesure l'écart entre la sortie $y$ et la sortie voulue $\hat{y}$
sur $N$ valeurs :

```math
L = \frac{1}{N} \sum_i (y_i - \hat{y}_i)^2
```

Comme $y_i = \sum_a w_a x_{i+a}$, la dérivée par rapport au poids $w_a$ est

```math
\frac{\partial L}{\partial w_a} = \frac{2}{N} \sum_i (y_i - \hat{y}_i) \, x_{i+a}
```

C'est encore une corrélation, cette fois entre l'entrée et l'erreur. On corrige ensuite chaque poids avec
un taux d'apprentissage $\eta$ :

```math
w_a \leftarrow w_a - \eta \, \frac{\partial L}{\partial w_a}
```

Dans l'animation, la sortie voulue est celle du noyau de Sobel. Le réseau ne voit jamais ce noyau, et le retrouve
en une trentaine d'étapes.
