"""Produit de convolution écrit à la main avec NumPy, pour comprendre.

Deux fonctions :
  convolution(x, noyau)   un seul noyau, sur une entrée 1D, 2D, 3D...
  couche_conv(x, poids)   ce que fait une couche nn.Conv1d / Conv2d / Conv3d
"""
import numpy as np


def _par_axe(valeur, nd):
    """3 -> (3, 3) si nd=2 ; un tuple est rendu tel quel."""
    if np.isscalar(valeur):
        return (int(valeur),) * nd
    if len(valeur) != nd:
        raise ValueError(f"il faut {nd} valeurs (une par axe), reçu {valeur}")
    return tuple(valeur)


def taille_sortie(n, k, pas=1, marge=0, dilatation=1):
    """Nombre de positions où le noyau (taille k) tient dans l'entrée (taille n)."""
    etendue = dilatation * (k - 1) + 1
    return (n + 2 * marge - etendue) // pas + 1


def convolution(x, noyau, pas=1, marge=0, dilatation=1, retourner=False):
    """Fait glisser `noyau` sur `x`. Les deux doivent avoir le même nombre d'axes.

    pas (stride)          de combien de cases on avance à chaque fois
    marge (padding)       nombre de zéros ajoutés de chaque côté
    dilatation (dilation) écart entre les cases lues par le noyau
    retourner             False : ce que font les CNN (corrélation croisée)
                          True  : la convolution des mathématiques
    """
    x, noyau = np.asarray(x, dtype=float), np.asarray(noyau, dtype=float)
    if x.ndim != noyau.ndim:
        raise ValueError(f"entrée à {x.ndim} axe(s) mais noyau à {noyau.ndim} axe(s)")
    nd = x.ndim
    pas, marge, dilatation = (_par_axe(v, nd) for v in (pas, marge, dilatation))

    if retourner:
        noyau = np.flip(noyau)
    x = np.pad(x, [(m, m) for m in marge])

    # la marge est déjà dans x, donc on ne la recompte pas ici
    forme = tuple(taille_sortie(n, k, p, 0, d)
                  for n, k, p, d in zip(x.shape, noyau.shape, pas, dilatation))
    if min(forme) < 1:
        raise ValueError(f"noyau {noyau.shape} trop grand pour l'entrée {x.shape}")

    sortie = np.zeros(forme)
    for position in np.ndindex(forme):
        fenetre = tuple(slice(i * p, i * p + d * (k - 1) + 1, d)
                        for i, p, d, k in zip(position, pas, dilatation, noyau.shape))
        sortie[position] = np.sum(x[fenetre] * noyau)   # <- toute la convolution est ici
    return sortie


def couche_conv(x, poids, biais=None, **options):
    """Une couche de convolution complète, avec des canaux.

    x      (canaux_entree, *taille)                  ex. image RGB : (3, H, L)
    poids  (canaux_sortie, canaux_entree, *noyau)    ex. (16, 3, 5, 5)
    sortie (canaux_sortie, *nouvelle_taille)

    Pour chaque canal de sortie : un noyau par canal d'entrée, puis on additionne.
    """
    x, poids = np.asarray(x, dtype=float), np.asarray(poids, dtype=float)
    if x.shape[0] != poids.shape[1]:
        raise ValueError(f"x a {x.shape[0]} canaux, les poids en attendent {poids.shape[1]}")
    sorties = []
    for s in range(poids.shape[0]):
        carte = sum(convolution(x[c], poids[s, c], **options) for c in range(x.shape[0]))
        sorties.append(carte + (0 if biais is None else biais[s]))
    return np.stack(sorties)
