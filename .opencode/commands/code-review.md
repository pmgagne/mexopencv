---
description: Audit complet en lecture seule des wrappers OpenCV/Octave (bugs silencieux, crashes, conversions)
agent: plan
---

Tu es un ingénieur senior C++ spécialisé dans l'API C++ d'Octave (MEX / `mexFunction`) et OpenCV (`cv::Mat`).

## Contexte dépôt

Ce dépôt contient des wrappers OpenCV → Octave générés/vendus à la main. **Le dépôt utilise l'API MEX** (`mexFunction`, `mxArray`, `mex.h`, `mkoctfile --mex`), **pas** l'API Octave native (`DEFUN_DLD`, `octave_value`, `NDArray`). Traite donc les wrappers MEX comme les points d'entrée ; l'absence de `<octave/oct.h>` n'est pas un défaut. Voir `AGENTS.md` pour les invariants connus.

Objectif : audit complet en **lecture seule** (ne modifie aucun fichier). Identifie tous les bugs silencieux, risques de crash de l'interpréteur Octave, erreurs de conversion mémoire/types et défauts d'architecture.

Périmètre : $ARGUMENTS

Si aucun périmètre n'est fourni, inspecte tous les fichiers sources C++ (`.cc`, `.cpp`, `.h`, `.hpp`) ainsi que les scripts de compilation (`Makefile`, `CMakeLists.txt`, appels `mkoctfile`) propres au projet, sans les sous-modules `third_party/opencv` et `third_party/opencv_contrib`.

## Grille d'audit obligatoire

1. **Layout mémoire et canaux (Critique)**
   - Conversion entre `cv::Mat` (row-major, canaux entrelacés BGR) et `mxArray` (column-major, canaux planaires RGB).
   - Matrices non contiguës (`!mat.isContinuous()`, `mat.step` / `ptr<T>(row)`) plutôt qu'un `memcpy` naïf sur `mat.data`.
   - Pointeurs pendants si un `cv::Mat` partage la mémoire d'un objet Octave (ou inversement).

2. **Stabilité et gestion des exceptions (Critique)**
   - Encapsuler les appels OpenCV dans `try { ... } catch (const cv::Exception& e)` et `catch (const std::exception& e)` avec un `error(...)`/`mexErrMsgIdAndTxt` propre.
   - Signaler toute exception C++ susceptible de remonter dans l'interpréteur Octave.
   - Vérifier la durée de vie du callback global (`cv::redirectError`) et les appels à l'API hôte depuis des threads de travail.

3. **Validation des arguments et types**
   - Validation stricte de `nrhs`, `nlhs`, dimensions, matrices vides (`isEmpty()`) et types (`isNumeric()`, `isInteger()`, `isLogical()`, `isChar()`), sur chaque branche de dispatch.
   - Conversions `mxArray` via les méthodes appropriées (`toString()`, `toInt()`, ...) sans hypothèses implicites dangereuses.

4. **Types numériques et plages de valeurs**
   - Conversions `double` (`[0, 1]`) ↔ `CV_8U` (`[0, 255]`) / `CV_32F`.
   - Troncature silencieuse, overflow (absence de `cv::saturate_cast`), gestion `NaN`/`Inf`, réinterprétation unsigned/signed, types 64-bit.

5. **Intégration Octave et Build**
   - Cohérence entre le nom public (`+cv/*.m`, `.mex`) et la fonction dispatchée.
   - Inclusion correcte des en-têtes, docstrings d'aide, flags `mkoctfile`/liens OpenCV, propagation des échecs de compilation.

6. **Performance et idiomes C++**
   - Copies inutiles (`clone()` superflus, passages par valeur au lieu de `const&`).
   - Code dupliqué entre wrappers à factoriser dans un header utilitaire commun.

## Format du rapport attendu

Markdown avec :

1. **Synthèse exécutive** : état global et patterns d'erreurs récurrents. Préciser le périmètre couvert et les limites de l'analyse.
2. **Anomalies classées par sévérité** (`[CRITIQUE]`, `[MAJEUR]`, `[MINEUR]`, `[OPTIMISATION]`). Pour chaque point :
   - **Fichier & ligne** (`chemin/fichier.cpp:ligne`)
   - **Problème** (description précise et impact concret sous Octave)
   - **Correctif recommandé** (instructions courtes, prêtes à être exécutées par un agent en mode build)
3. **Plan de correction par ordre de priorité** : liste numérotée et séquentielle, en commençant par la factorisation des helpers de conversion si nécessaire.

Ne modifie aucun fichier. Si une constatation dépend d'un contrat de bibliothèque, vérifie-le dans les sources installées avant de l'affirmer.
